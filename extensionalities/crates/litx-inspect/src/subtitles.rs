//! Module: glassbox-inspect pure-Rust subtitle (.vtt, .srt) inspection and extraction.
//! File: subtitles.rs.
//! Responsibility: Inspect WebVTT and SubRip subtitle tracks (cue count, track duration,
//! optional WEBVTT title, zero cue body prose in `inspect`) and extract clean timestamped
//! cues as `NativeUnit::TimeInterval` units emitting canonical `bodymatter:v1` `<time>` markers.

use crate::metadata::{add_count, add_diagnostic, add_property, add_provenance, mark_partial};
use crate::opml::truncate_chars;
use crate::reports::{
    AudioMetadataSignals, Completeness, ContentOrigin, ContentUnit, DiagnosticSeverity,
    DiagnosticStage, DocumentMetadata, EmbeddedMetadataField, ExtractionProvenance, FactSource,
    NativeUnit, SupportStatus,
};
use crate::{InspectOptions, InspectReport};
use std::io::{Read, Seek, SeekFrom};

const MAX_SUBTITLE_BYTES: usize = 16 << 20;
const MAX_SUBTITLE_CUES: usize = 65_536;
const MAX_CUE_CHARS: usize = 65_536;

struct SubtitleCue {
    start_ms: u64,
    end_ms: u64,
    text: String,
}

struct ParsedSubtitles {
    title: Option<String>,
    cues: Vec<SubtitleCue>,
    duration_ms: Option<u64>,
    truncated: bool,
    has_vtt_header: bool,
    has_valid_cue_block: bool,
}

/// Parses a WebVTT or SubRip timestamp (`HH:MM:SS.mmm`, `MM:SS.mmm`, or `HH:MM:SS,mmm`) into milliseconds.
fn parse_timestamp_ms(raw: &str) -> Option<u64> {
    let token = raw.split_whitespace().next()?.trim();
    let (hms, frac_str) = token
        .split_once('.')
        .or_else(|| token.split_once(','))
        .unwrap_or((token, "0"));
    let parts: Vec<&str> = hms.split(':').collect();
    let (hours, mins, secs) = match parts.as_slice() {
        [h, m, s] => (
            h.parse::<u64>().ok()?,
            m.parse::<u64>().ok()?,
            s.parse::<u64>().ok()?,
        ),
        [m, s] => (0u64, m.parse::<u64>().ok()?, s.parse::<u64>().ok()?),
        _ => return None,
    };
    if mins >= 60 || secs >= 60 {
        return None;
    }
    let digits: String = frac_str
        .chars()
        .take_while(char::is_ascii_digit)
        .take(3)
        .collect();
    let ms = match digits.len() {
        0 => 0u64,
        1 => digits.parse::<u64>().ok()? * 100,
        2 => digits.parse::<u64>().ok()? * 10,
        _ => digits.parse::<u64>().ok()?,
    };
    hours
        .checked_mul(3_600_000)?
        .checked_add(mins.checked_mul(60_000)?)?
        .checked_add(secs.checked_mul(1_000)?)?
        .checked_add(ms)
}

/// Parses a `start --> end` timing line, returning `(start_ms, end_ms)` when valid.
fn parse_timing_line(line: &str) -> Option<(u64, u64)> {
    let (left, right) = line.split_once("-->")?;
    let start = parse_timestamp_ms(left.trim())?;
    let end = parse_timestamp_ms(right.trim())?;
    Some((start, end.max(start)))
}

/// Extracts the full speaker name from a WebVTT voice tag body (`v Jane Doe` or `v.c1.c2 Jane Doe`).
///
/// Accepts the trimmed content between `<` and `>`. Strips the leading `v` and any `.class`
/// annotations before the first ASCII whitespace, returning the remaining speaker name or `None`
/// when the tag is not a voice tag or omits a speaker name. Performs no I/O and cannot fail.
fn parse_vtt_voice_speaker(tag: &str) -> Option<&str> {
    let rest = tag.strip_prefix('v')?;
    let speaker = if let Some(after_ws) = rest.strip_prefix([' ', '\t']) {
        after_ws.trim()
    } else if rest.starts_with('.') {
        let idx = rest.find(|c: char| c.is_ascii_whitespace())?;
        rest[idx..].trim()
    } else {
        return None;
    };
    (!speaker.is_empty()).then_some(speaker)
}

/// Decodes one HTML entity body (between `&` and `;`) into a single non-NUL Unicode scalar.
///
/// Supports `&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&nbsp;`, decimal `&#...;`, and
/// hexadecimal `&#x...;` / `&#X...;`. Returns `None` for unrecognized or invalid entities.
fn decode_html_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .filter(|&c| c != '\0')
        }
        _ if entity.starts_with('#') => entity[1..]
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .filter(|&c| c != '\0'),
        _ => None,
    }
}

/// Decodes HTML entities in a single left-to-right pass without re-scanning decoded output.
///
/// Accepts markup-stripped cue text. Returns decoded text so `&amp;lt;tag&amp;gt;` becomes
/// `&lt;tag&gt;` rather than `<tag>`. Performs no I/O and cannot fail.
fn decode_html_entities_single_pass(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];
        let max_scan = after_amp.len().min(12);
        if let Some(semi_idx) = after_amp.as_bytes()[..max_scan]
            .iter()
            .position(|&b| b == b';')
            && let Some(decoded) = decode_html_entity(&after_amp[..semi_idx])
        {
            out.push(decoded);
            rest = &after_amp[semi_idx + 1..];
            continue;
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

/// Returns `true` when the content between `{` and `}` is a recognized ASS/SSA override tag
/// (`{\...}`) or legacy SRT formatting tag (`{b}`, `{i}`, `{u}`, `{s}`, `{font...}`, and their
/// closing tags, case-insensitive).
fn is_subtitle_brace_override(inner: &str) -> bool {
    if inner.starts_with('\\') {
        return true;
    }
    let lower = inner.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "b" | "/b" | "i" | "/i" | "u" | "/u" | "s" | "/s" | "/font"
    ) {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("font") {
        return rest.is_empty() || rest.starts_with([' ', '\t', '=']);
    }
    false
}

/// Strips WebVTT/SRT `<...>` and recognized ASS/SRT `{...}` override tags while preserving
/// literal brace-delimited prose, decodes HTML entities in one pass, and escapes raw `<`/`>`
/// for Markdown safety.
fn clean_cue_text(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '<' {
            let mut probe = chars.clone();
            let mut tag = String::new();
            let mut closed = false;
            for next in probe.by_ref() {
                if next == '>' {
                    closed = true;
                    break;
                }
                tag.push(next);
            }
            if closed {
                chars = probe;
                if let Some(speaker) = parse_vtt_voice_speaker(tag.trim()) {
                    if !stripped.is_empty() && !stripped.ends_with('\n') {
                        stripped.push(' ');
                    }
                    stripped.push_str(speaker);
                    stripped.push_str(": ");
                }
                continue;
            }
        } else if ch == '{' {
            let mut probe = chars.clone();
            let mut inner = String::new();
            let mut closed = false;
            for next in probe.by_ref() {
                if next == '}' {
                    closed = true;
                    break;
                }
                inner.push(next);
            }
            if closed && is_subtitle_brace_override(&inner) {
                chars = probe;
                continue;
            }
        }
        stripped.push(ch);
    }
    let decoded = decode_html_entities_single_pass(&stripped);
    decoded
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .trim()
        .to_owned()
}

/// Splits normalized subtitle text into blocks delimited by blank or whitespace-only lines.
fn split_subtitle_blocks(normalized: &str) -> Vec<Vec<&str>> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    for line in normalized.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(trimmed);
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }
    blocks
}

/// Checks the WebVTT signature rule: after stripping an optional UTF-8 BOM (`\u{FEFF}`),
/// the input must start with `"WEBVTT"` followed immediately by EOF, `\n`, `\r`, `' '`, or `'\t'`.
fn has_valid_webvtt_header(raw_text: &str) -> bool {
    let text = raw_text.trim_start_matches('\u{FEFF}');
    let Some(rest) = text.strip_prefix("WEBVTT") else {
        return false;
    };
    rest.is_empty() || rest.starts_with(['\n', '\r', ' ', '\t'])
}

fn parse_subtitles(raw_text: &str, is_vtt: bool) -> ParsedSubtitles {
    let text = raw_text.trim_start_matches('\u{FEFF}');
    let has_vtt_header = is_vtt && has_valid_webvtt_header(raw_text);
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut title = None;
    let mut cues = Vec::new();
    let mut max_end: Option<u64> = None;
    let mut truncated = false;
    let mut has_valid_cue_block = false;

    for (block_idx, lines) in split_subtitle_blocks(&normalized).into_iter().enumerate() {
        if has_vtt_header && block_idx == 0 {
            if let Some(after_magic) = lines[0].strip_prefix("WEBVTT") {
                let header_rest = after_magic.trim_start_matches([' ', '\t', '-', ':']).trim();
                if !header_rest.is_empty() {
                    title = Some(truncate_chars(header_rest, 256));
                }
            }
            continue;
        }
        if is_vtt
            && (lines[0].starts_with("NOTE")
                || lines[0].starts_with("STYLE")
                || lines[0].starts_with("REGION"))
        {
            continue;
        }

        let Some(timing_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((start_ms, end_ms)) = parse_timing_line(lines[timing_idx]) else {
            continue;
        };
        has_valid_cue_block = true;
        max_end = Some(max_end.map_or(end_ms, |prev| prev.max(end_ms)));

        let payload = lines[timing_idx + 1..].join("\n");
        let cleaned = clean_cue_text(&payload);
        if cleaned.is_empty() {
            continue;
        }
        if cues.len() >= MAX_SUBTITLE_CUES {
            truncated = true;
            break;
        }
        cues.push(SubtitleCue {
            start_ms,
            end_ms,
            text: truncate_chars(&cleaned, MAX_CUE_CHARS),
        });
    }

    ParsedSubtitles {
        title,
        cues,
        duration_ms: max_end,
        truncated,
        has_vtt_header,
        has_valid_cue_block,
    }
}

/// Inspects a WebVTT (`.vtt`) or SubRip (`.srt`) subtitle file without leaking cue prose.
pub(crate) fn inspect_subtitle_reader<R: Read + Seek>(
    reader: &mut R,
    ext: &str,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let mut raw = Vec::new();
    reader
        .take((MAX_SUBTITLE_BYTES + 1) as u64)
        .read_to_end(&mut raw)?;
    let capped = raw.len() > MAX_SUBTITLE_BYTES;
    if capped {
        raw.truncate(MAX_SUBTITLE_BYTES);
    }
    let text = String::from_utf8_lossy(&raw);
    let is_vtt_ext = ext.trim_start_matches('.').eq_ignore_ascii_case("vtt");
    let has_vtt_sig = has_valid_webvtt_header(&text);
    let is_vtt = is_vtt_ext || has_vtt_sig;
    if is_vtt_ext && !has_vtt_sig {
        return Err("WebVTT file is missing mandatory WEBVTT header".into());
    }
    let parsed = parse_subtitles(&text, is_vtt);
    if is_vtt {
        if !parsed.has_vtt_header {
            return Err("WebVTT file is missing mandatory WEBVTT header".into());
        }
    } else if !parsed.has_valid_cue_block {
        return Err("input has neither a valid WEBVTT header nor timestamped subtitle cues".into());
    }

    let (canonical_ext, mime, name) = if is_vtt {
        ("vtt", "text/vtt", "WebVTT Subtitles")
    } else {
        ("srt", "application/x-subrip", "SubRip Subtitles")
    };
    let (_, disagreement) =
        crate::detect::format_type(None, Some(canonical_ext), &metadata.format.extension);
    metadata.format.detected_mime = Some(mime.to_owned());
    metadata.format.detected_name = Some(name.to_owned());
    metadata.format.bucket = "Subtitles".to_owned();
    metadata.format.basis = if is_vtt { "bytes" } else { "extension" }.to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "subtitle-cue-parser".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    if let Some(title) = parsed.title {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            title,
            Completeness::Exact,
        );
    }
    add_count(
        metadata,
        NativeUnit::TimeInterval,
        Some(parsed.cues.len() as u64),
        FactSource::NativeStructure,
        if capped || parsed.truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    if let Some(duration_ms) = parsed.duration_ms {
        metadata.audio = Some(AudioMetadataSignals {
            container: Some(canonical_ext.to_owned()),
            duration_ms: Some(duration_ms),
            ..AudioMetadataSignals::default()
        });
    }
    if capped || parsed.truncated {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "subtitle inspection reached byte or cue cap",
            None,
        );
        mark_partial(metadata);
    }
    add_provenance(
        metadata,
        "subtitle-cue-parser",
        "cue-headers",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts WebVTT (`.vtt`) or SubRip (`.srt`) cues into timestamped `NativeUnit::TimeInterval` units.
pub(crate) fn extract_subtitle_bytes(
    bytes: &[u8],
    ext: &str,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let capped = bytes.len() > MAX_SUBTITLE_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_SUBTITLE_BYTES)];
    let text = String::from_utf8_lossy(slice);
    let is_vtt_ext = ext.trim_start_matches('.').eq_ignore_ascii_case("vtt");
    let has_vtt_sig = has_valid_webvtt_header(&text);
    let is_vtt = is_vtt_ext || has_vtt_sig;
    if is_vtt_ext && !has_vtt_sig {
        report.error(
            "subtitles",
            "WebVTT file is missing mandatory WEBVTT header",
        );
        return;
    }
    let parsed = parse_subtitles(&text, is_vtt);
    if is_vtt {
        if !parsed.has_vtt_header {
            report.error(
                "subtitles",
                "WebVTT file is missing mandatory WEBVTT header",
            );
            return;
        }
    } else if !parsed.has_valid_cue_block {
        report.error(
            "subtitles",
            "input has neither a valid WEBVTT header nor timestamped subtitle cues",
        );
        return;
    }
    let truncated = capped || parsed.truncated;

    let non_empty = parsed.cues;

    if let Some(selection) = &options.native_selection {
        let plan = match crate::selection::begin(
            report,
            selection,
            NativeUnit::TimeInterval,
            non_empty.len() as u64,
        ) {
            Ok(p) => p,
            Err(_) => return,
        };
        if truncated {
            report.native_available.completeness = Completeness::Partial;
            report.text.truncated = true;
        }
        let mut remaining = options.max_chars;
        for (idx, cue) in non_empty.into_iter().enumerate() {
            let number = idx as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            if remaining == 0 {
                report.text.truncated = true;
                break;
            }
            let len = cue.text.chars().count();
            let body = if len > remaining {
                report.text.truncated = true;
                truncate_chars(&cue.text, remaining)
            } else {
                cue.text
            };
            remaining = remaining.saturating_sub(body.chars().count());
            let end_ms = if cue.end_ms > cue.start_ms {
                cue.end_ms
            } else {
                cue.start_ms.saturating_add(1)
            };
            report.native_units.push(ContentUnit {
                unit_index: number,
                unit: NativeUnit::TimeInterval,
                source_part: None,
                label: None,
                marker_index: None,
                start_ms: Some(cue.start_ms),
                end_ms: Some(end_ms),
                status: None,
                text: Some(body),
                rows: Vec::new(),
                provenance: vec![ExtractionProvenance {
                    reader: "subtitle-cue-parser".into(),
                    stage: "subtitle-extract".into(),
                    source: FactSource::NativeStructure,
                    origin: ContentOrigin::Native,
                    ocr: None,
                }],
                completeness: Completeness::Exact,
            });
        }
    } else {
        let joined = non_empty
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        report.append_text(&joined, options.max_chars);
        if truncated {
            report.text.truncated = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reports::NativeUnit;
    use std::io::Cursor;

    #[test]
    fn clean_cue_text_preserves_literal_braces() {
        assert_eq!(clean_cue_text("The set is {2, 3}."), "The set is {2, 3}.");
        assert_eq!(
            clean_cue_text("Meet at {building B}"),
            "Meet at {building B}"
        );
        assert_eq!(clean_cue_text("Payload {foo: 1}"), "Payload {foo: 1}");
        assert_eq!(clean_cue_text("{fontastic} word"), "{fontastic} word");
    }

    #[test]
    fn clean_cue_text_strips_ass_and_legacy_srt_overrides() {
        assert_eq!(clean_cue_text(r"{\an8}{\pos(10,20)}Top line"), "Top line");
        assert_eq!(
            clean_cue_text(r"{i}Italic{/i} {B}Bold{/B} {font color=#fff}Text{/font}"),
            "Italic Bold Text"
        );
        assert_eq!(
            clean_cue_text(r##"{\an5}{font color="#fff"}Set {2, 3}{/font}"##),
            "Set {2, 3}"
        );
    }

    #[test]
    fn empty_vtt_with_valid_header_is_accepted_in_inspect_and_extract() {
        let vtt = b"WEBVTT\n";
        let mut cursor = Cursor::new(vtt.as_slice());
        let mut metadata = DocumentMetadata::default();
        metadata.format.extension = "vtt".to_owned();
        inspect_subtitle_reader(&mut cursor, "vtt", &mut metadata)
            .expect("valid header-only VTT should inspect cleanly");
        let cue_count = metadata
            .counts
            .iter()
            .find(|c| c.unit == NativeUnit::TimeInterval)
            .and_then(|c| c.value);
        assert_eq!(cue_count, Some(0));

        let mut report = InspectReport::default();
        let options = InspectOptions::default();
        extract_subtitle_bytes(vtt, "vtt", &mut report, &options);
        assert!(
            report.errors.is_empty(),
            "valid empty VTT should not error: {:?}",
            report.errors
        );
        assert!(report.text.content.is_empty());
    }

    #[test]
    fn headerless_timestamped_vtt_is_rejected_in_inspect_and_extract() {
        let bad_vtt = b"00:00:01.000 --> 00:00:02.000\nHello world\n";
        for ext in ["vtt", "VTT"] {
            let mut cursor = Cursor::new(bad_vtt.as_slice());
            let mut metadata = DocumentMetadata::default();
            metadata.format.extension = ext.to_owned();
            assert!(
                inspect_subtitle_reader(&mut cursor, ext, &mut metadata).is_err(),
                "headerless .{ext} must fail inspect"
            );

            let mut report = InspectReport::default();
            let options = InspectOptions::default();
            extract_subtitle_bytes(bad_vtt, ext, &mut report, &options);
            assert!(
                !report.errors.is_empty(),
                "headerless .{ext} must record an extraction error"
            );
        }
    }

    #[test]
    fn normal_srt_is_accepted_in_inspect_and_extract() {
        let srt = b"1\n00:00:01,000 --> 00:00:02,500\nThe set is {2, 3}.\n\n2\n00:00:03,000 --> 00:00:04,000\n{\\an8}{i}Second{/i}\n";
        let mut cursor = Cursor::new(srt.as_slice());
        let mut metadata = DocumentMetadata::default();
        metadata.format.extension = "srt".to_owned();
        inspect_subtitle_reader(&mut cursor, "srt", &mut metadata)
            .expect("normal SRT should inspect cleanly");
        let cue_count = metadata
            .counts
            .iter()
            .find(|c| c.unit == NativeUnit::TimeInterval)
            .and_then(|c| c.value);
        assert_eq!(cue_count, Some(2));

        let mut report = InspectReport::default();
        let options = InspectOptions::default();
        extract_subtitle_bytes(srt, "srt", &mut report, &options);
        assert!(
            report.errors.is_empty(),
            "normal SRT should not error: {:?}",
            report.errors
        );
        assert!(report.text.content.contains("The set is {2, 3}."));
        assert!(report.text.content.contains("Second"));
        assert!(!report.text.content.contains(r"\an8"));
    }
}

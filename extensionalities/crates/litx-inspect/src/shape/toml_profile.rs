//! Module: glassbox-inspect streaming TOML shape profiler.
//! File: shape/toml_profile.rs.
//! Responsibility: Stream bounded TOML inputs through DeserializeSeed into zero-content ShapeProfile::Tree ASTs without retaining DOM or payload values.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, NodeAcc, ShapeNode, ShapeProfile, ShapeResult, finalize, merge_node,
    shape_warning,
};
use crate::shape::io::{
    BoundedReader, TOML_SCAN_CAP_BYTES, is_scan_cap_error, open_regular_readonly,
};
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::Path;

/// Internal serde map key emitted by `toml_datetime` when deserializing TOML datetime values.
const TOML_DATETIME_FIELD: &str = "$__toml_private_datetime";

/// Structured output returned by the TOML shape profiler.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TomlShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) total_scalars: u64,
}

/// Profiles a TOML file on disk into a zero-content [`ShapeProfile::Tree`].
///
/// Accepts a regular file path. Opens the file read-only without following
/// symlinks via [`open_regular_readonly`] and reads at most
/// [`TOML_SCAN_CAP_BYTES`] (16 MiB) through [`profile_toml_reader`].
/// Returns [`TomlShapeOutput`] or a content-free error on I/O, UTF-8, or
/// malformed TOML failures.
pub(crate) fn profile_toml(path: &Path) -> Result<TomlShapeOutput, Box<dyn std::error::Error>> {
    let (file, _len) = open_regular_readonly(path)?;
    profile_toml_reader(file, TOML_SCAN_CAP_BYTES)
}

/// Profiles a TOML document from any [`Read`] source under an explicit byte scan cap.
///
/// Accepts an arbitrary reader `R` and `scan_cap` in bytes. Wraps `reader` in
/// [`BoundedReader`] so inputs exceeding `scan_cap` stop before allocating past
/// the limit and return a partial [`ShapeResult`] with `scan_cap_hit = true`
/// and diagnostic `"shape_scan_cap_exceeded"`. Valid inputs stream through
/// `toml::de::Deserializer::parse` via a zero-DOM [`DeserializeSeed`] visitor
/// directly into [`NodeAcc`] + [`AstBudget`] without retaining payload values.
/// TOML datetimes (`$__toml_private_datetime`) project cleanly to
/// [`CanonicalType::String`].
pub(crate) fn profile_toml_reader<R: Read>(
    reader: R,
    scan_cap: u64,
) -> Result<TomlShapeOutput, Box<dyn std::error::Error>> {
    let mut bounded = BoundedReader::new(reader, scan_cap);
    let mut bytes = Vec::new();
    if let Err(err) = bounded.read_to_end(&mut bytes) {
        if is_scan_cap_error(&err) {
            let root = ShapeNode::Object {
                field_order: Vec::new(),
                fields: BTreeMap::new(),
                total_instances: 0,
                truncated: true,
            };
            let shape = ShapeResult {
                profile: ShapeProfile::Tree {
                    root,
                    truncated: true,
                },
                truncated: true,
                scan_cap_hit: true,
                metadata_cap_hit: false,
                diagnostics: vec![shape_warning(
                    "shape_scan_cap_exceeded",
                    "TOML input exceeds 16 MiB scan cap",
                )],
            };
            return Ok(TomlShapeOutput {
                shape,
                total_scalars: 0,
            });
        }
        return Err(format!("TOML read error: {err}").into());
    }

    let text = String::from_utf8(bytes).map_err(|_| "invalid UTF-8 in TOML input")?;
    let deserializer = toml::de::Deserializer::parse(&text).map_err(content_free_toml_error)?;

    let mut budget = AstBudget::new();
    let seed = TomlShapeSeed {
        budget: &mut budget,
        depth: 0,
    };
    let root_acc = seed
        .deserialize(deserializer)
        .map_err(content_free_toml_error)?;
    let budgeted_root = root_acc.into_budgeted_root(&mut budget);
    let finalized_root = finalize(budgeted_root);
    let truncated = budget.truncated();
    let total_scalars = budget.total_scalars();
    let shape = ShapeResult::from_budget(
        ShapeProfile::Tree {
            root: finalized_root,
            truncated,
        },
        &budget,
    );

    Ok(TomlShapeOutput {
        shape,
        total_scalars,
    })
}

/// Converts a [`toml::de::Error`] into a content-free message that never echoes source text.
///
/// Accepts a `toml::de::Error`. Emits only the byte offset from `err.span()`
/// when available, avoiding `toml::de::Error`'s `Display` implementation which
/// prints raw TOML source lines. Cannot fail.
fn content_free_toml_error(err: toml::de::Error) -> Box<dyn std::error::Error> {
    match err.span() {
        Some(span) => format!("malformed TOML near byte offset {}", span.start).into(),
        None => "malformed TOML input".into(),
    }
}

/// Creates a local frame [`AstBudget`] bounded by the remaining headroom of `parent`.
///
/// Accepts a reference to the enclosing [`AstBudget`]. Returns a fresh budget
/// configured with the remaining node and key-byte ceilings so child tables and
/// arrays enforce caps and map collapse before grafting into their parent.
fn remaining_budget(parent: &AstBudget) -> AstBudget {
    let mut child = AstBudget::new();
    child.max_depth = parent.max_depth;
    child.max_object_keys = parent.max_object_keys;
    child.map_collapse_key_threshold = parent.map_collapse_key_threshold;
    child.max_unique_nodes = parent
        .max_unique_nodes
        .saturating_sub(parent.unique_nodes());
    child.max_retained_key_bytes = parent
        .max_retained_key_bytes
        .saturating_sub(parent.retained_key_bytes());
    child
}

/// Propagates any cap hits recorded on `child` into `parent`.
///
/// Accepts mutable `parent` and completed `child` budgets. Cannot fail.
fn propagate_caps(parent: &mut AstBudget, child: &AstBudget) {
    for &cap in child.caps_hit() {
        parent.record_cap(cap);
    }
}

/// Counts decimal digits of an unsigned 128-bit integer without heap allocation.
///
/// Accepts a `u128`. Returns its base-10 character/byte length (at least 1). Cannot fail.
fn formatted_u128_len(mut value: u128) -> u64 {
    let mut digits = 1u64;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

/// Counts decimal characters of a signed 128-bit integer (including `-`) without heap allocation.
///
/// Accepts an `i128`. Uses `unsigned_abs` so `i128::MIN` never overflows. Cannot fail.
fn formatted_i128_len(value: i128) -> u64 {
    if value < 0 {
        1 + formatted_u128_len(value.unsigned_abs())
    } else {
        formatted_u128_len(value as u128)
    }
}

/// Zero-allocation [`fmt::Write`] sink that measures formatted byte lengths without storing text.
struct CountingFmt(u64);

impl fmt::Write for CountingFmt {
    /// Adds `s.len()` to the running byte count without retaining `s`.
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0 = self.0.saturating_add(s.len() as u64);
        Ok(())
    }
}

/// Measures the formatted UTF-8 byte length of an `f64` without allocating or retaining text.
///
/// Accepts an `f64`. Returns its formatted byte count. Cannot fail.
fn formatted_f64_len(value: f64) -> u64 {
    let mut counter = CountingFmt(0);
    let _ = fmt::Write::write_fmt(&mut counter, format_args!("{value}"));
    counter.0
}

/// Zero-DOM [`DeserializeSeed`] streaming TOML values directly into [`NodeAcc`].
struct TomlShapeSeed<'a> {
    budget: &'a mut AstBudget,
    depth: usize,
}

impl<'de> DeserializeSeed<'de> for TomlShapeSeed<'_> {
    type Value = NodeAcc;

    /// Deserializes any TOML value directly into a zero-content [`NodeAcc`].
    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for TomlShapeSeed<'_> {
    type Value = NodeAcc;

    /// Describes the expected value for serde diagnostics.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid TOML value")
    }

    /// Visits a boolean scalar and records only its formatted byte length (`4` or `5`).
    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        let bytes = if v { 4 } else { 5 };
        Ok(NodeAcc::scalar(CanonicalType::Boolean, bytes))
    }

    /// Visits a signed 64-bit integer and records only its decimal byte length.
    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(
            CanonicalType::Integer,
            formatted_i128_len(i128::from(v)),
        ))
    }

    /// Visits an unsigned 64-bit integer and records only its decimal byte length.
    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(
            CanonicalType::Integer,
            formatted_u128_len(u128::from(v)),
        ))
    }

    /// Visits a signed 128-bit integer and records only its decimal byte length.
    fn visit_i128<E>(self, v: i128) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(
            CanonicalType::Integer,
            formatted_i128_len(v),
        ))
    }

    /// Visits an unsigned 128-bit integer and records only its decimal byte length.
    fn visit_u128<E>(self, v: u128) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(
            CanonicalType::Integer,
            formatted_u128_len(v),
        ))
    }

    /// Visits a 64-bit floating-point number and records only its formatted byte length.
    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(CanonicalType::Float, formatted_f64_len(v)))
    }

    /// Visits a borrowed string scalar and records only its UTF-8 byte length.
    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(CanonicalType::String, v.len() as u64))
    }

    /// Visits an owned string scalar, measures its UTF-8 byte length, and drops it immediately.
    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        let len = v.len() as u64;
        drop(v);
        self.budget.record_scalar();
        Ok(NodeAcc::scalar(CanonicalType::String, len))
    }

    /// Visits a null/unit value and records a null scalar observation.
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::null())
    }

    /// Visits an optional `None` value as null.
    fn visit_none<E>(self) -> Result<Self::Value, E> {
        self.budget.record_scalar();
        Ok(NodeAcc::null())
    }

    /// Visits an optional `Some` value by delegating to the inner deserializer.
    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    /// Visits a TOML array or array-of-tables, folding all elements into one [`NodeAcc::Array`].
    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        if !self.budget.check_depth(self.depth) {
            while seq.next_element::<IgnoredAny>()?.is_some() {}
            return Ok(NodeAcc::empty_array());
        }

        let mut frame_budget = remaining_budget(self.budget);
        let mut count = 0u64;
        let mut element_shape: Option<NodeAcc> = None;

        while let Some(elem) = seq.next_element_seed(TomlShapeSeed {
            budget: self.budget,
            depth: self.depth + 1,
        })? {
            count = count.saturating_add(1);
            match &mut element_shape {
                None => {
                    element_shape = Some(elem.into_budgeted_root(&mut frame_budget));
                }
                Some(acc) => {
                    merge_node(acc, elem, &mut frame_budget);
                }
            }
        }

        propagate_caps(self.budget, &frame_budget);
        Ok(NodeAcc::array_of(count, element_shape))
    }

    /// Visits a TOML table, inline table, or `toml_datetime` tagged map.
    ///
    /// Detects `toml_datetime`'s single-entry `"$__toml_private_datetime"` map
    /// and projects it cleanly to [`CanonicalType::String`] without retaining
    /// the datetime text. All regular tables accumulate into [`NodeAcc::Object`]
    /// (with automatic `>64`-key `Map` collapse and `1,024`-key ceiling).
    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let Some(first_key) = map.next_key::<String>()? else {
            if !self.budget.check_depth(self.depth) {
                return Ok(NodeAcc::Object {
                    field_order: Vec::new(),
                    fields: BTreeMap::new(),
                    total_instances: 1,
                    truncated: true,
                });
            }
            return Ok(NodeAcc::empty_object());
        };

        // Handle TOML native datetimes represented in serde as `{ "$__toml_private_datetime": "..." }`.
        if first_key == TOML_DATETIME_FIELD {
            let first_val = map.next_value_seed(TomlShapeSeed {
                budget: self.budget,
                depth: self.depth,
            })?;
            let second_key = map.next_key::<String>()?;
            if second_key.is_none()
                && matches!(
                    first_val,
                    NodeAcc::Scalar {
                        value_type: CanonicalType::String,
                        ..
                    }
                )
            {
                return Ok(first_val);
            }

            // User table that literally contains a `$__toml_private_datetime` key alongside other entries or non-string value.
            if !self.budget.check_depth(self.depth) {
                if second_key.is_some() {
                    let _: IgnoredAny = map.next_value()?;
                }
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                return Ok(NodeAcc::Object {
                    field_order: Vec::new(),
                    fields: BTreeMap::new(),
                    total_instances: 1,
                    truncated: true,
                });
            }

            let mut frame_budget = remaining_budget(self.budget);
            let mut obj = NodeAcc::empty_object().into_budgeted_root(&mut frame_budget);
            obj.insert_field(first_key, first_val, 1, &mut frame_budget);
            if let Some(key2) = second_key {
                let val2 = map.next_value_seed(TomlShapeSeed {
                    budget: self.budget,
                    depth: self.depth + 1,
                })?;
                obj.insert_field(key2, val2, 1, &mut frame_budget);
            }
            while let Some(key) = map.next_key::<String>()? {
                let val = map.next_value_seed(TomlShapeSeed {
                    budget: self.budget,
                    depth: self.depth + 1,
                })?;
                obj.insert_field(key, val, 1, &mut frame_budget);
            }
            propagate_caps(self.budget, &frame_budget);
            return Ok(obj);
        }

        if !self.budget.check_depth(self.depth) {
            let _: IgnoredAny = map.next_value()?;
            while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
            return Ok(NodeAcc::Object {
                field_order: Vec::new(),
                fields: BTreeMap::new(),
                total_instances: 1,
                truncated: true,
            });
        }

        let mut frame_budget = remaining_budget(self.budget);
        let mut obj = NodeAcc::empty_object().into_budgeted_root(&mut frame_budget);

        let first_val = map.next_value_seed(TomlShapeSeed {
            budget: self.budget,
            depth: self.depth + 1,
        })?;
        obj.insert_field(first_key, first_val, 1, &mut frame_budget);

        while let Some(key) = map.next_key::<String>()? {
            let val = map.next_value_seed(TomlShapeSeed {
                budget: self.budget,
                depth: self.depth + 1,
            })?;
            obj.insert_field(key, val, 1, &mut frame_budget);
        }

        propagate_caps(self.budget, &frame_budget);
        Ok(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Verifies nested tables, array-of-tables, inline tables, all scalar types including
    /// TOML datetimes, numeric widening, and zero sentinel payload leakage.
    #[test]
    fn profile_toml_handles_tables_arrays_inline_tables_datetimes_and_zero_leakage() {
        let sentinel_title = "SECRET_TOML_TITLE_6621";
        let sentinel_owner = "SECRET_TOML_OWNER_7732";
        let toml_doc = format!(
            r#"
title = "{sentinel_title}"
port = 8080
ratio = 0.75
enabled = true
created_at = 2026-11-28T09:15:00Z
local_date = 2026-11-28
point = {{ x = 1, y = 2.5 }}

[owner]
name = "{sentinel_owner}"
active = false

[[servers]]
host = "alpha.internal"
weight = 10

[[servers]]
host = "beta.internal"
weight = 12.5
region = "eu-west"
"#
        );

        let out =
            profile_toml_reader(Cursor::new(toml_doc.as_bytes()), TOML_SCAN_CAP_BYTES).unwrap();
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert!(out.shape.diagnostics.is_empty());
        assert!(out.total_scalars >= 13);

        // Zero payload leakage check across serialized output.
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains(sentinel_title));
        assert!(!serialized.contains(sentinel_owner));
        assert!(!serialized.contains("alpha.internal"));
        assert!(!serialized.contains("beta.internal"));
        assert!(!serialized.contains("2026-11-28"));
        assert!(!serialized.contains("$__toml_private_datetime"));

        let ShapeProfile::Tree { root, truncated } = &out.shape.profile else {
            panic!("expected Tree profile");
        };
        assert!(!truncated);

        let ShapeNode::Object { fields, .. } = root else {
            panic!("expected root Object");
        };
        assert!(matches!(
            fields["title"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));
        assert!(matches!(
            fields["port"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Integer,
                ..
            }
        ));
        assert!(matches!(
            fields["ratio"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
        assert!(matches!(
            fields["enabled"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Boolean,
                ..
            }
        ));
        // Native TOML datetimes project cleanly to String with accurate byte length.
        match &fields["created_at"].shape {
            ShapeNode::Scalar {
                value_type,
                telemetry,
            } => {
                assert_eq!(*value_type, CanonicalType::String);
                assert_eq!(telemetry.count, 1);
                assert_eq!(telemetry.min_bytes, "2026-11-28T09:15:00Z".len() as u64);
            }
            other => panic!("expected String scalar for created_at, got {other:?}"),
        }
        assert!(matches!(
            fields["local_date"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));

        // Inline table `point` projects to Object.
        let ShapeNode::Object {
            fields: point_fields,
            ..
        } = &fields["point"].shape
        else {
            panic!("expected inline table point to project as Object");
        };
        assert!(matches!(
            point_fields["x"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Integer,
                ..
            }
        ));
        assert!(matches!(
            point_fields["y"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));

        // Array-of-tables `[[servers]]` folds fields and widens `weight` Integer + Float -> Float.
        let ShapeNode::Array {
            element_count,
            min_length,
            max_length,
            element_shape: Some(server_shape),
            ..
        } = &fields["servers"].shape
        else {
            panic!("expected servers Array");
        };
        assert_eq!(*element_count, 2);
        assert_eq!(*min_length, 2);
        assert_eq!(*max_length, 2);

        let ShapeNode::Object {
            fields: server_fields,
            total_instances,
            ..
        } = server_shape.as_ref()
        else {
            panic!("expected server element Object");
        };
        assert_eq!(*total_instances, 2);
        assert_eq!(server_fields["host"].presence_count, 2);
        assert_eq!(server_fields["weight"].presence_count, 2);
        assert_eq!(server_fields["region"].presence_count, 1);
        assert!(matches!(
            server_fields["weight"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
    }

    /// Verifies reduced `scan_cap` stops before allocating past the cap and reports `scan_cap_hit = true`.
    #[test]
    fn profile_toml_enforces_scan_cap_cleanly() {
        let mut big = String::new();
        for i in 0..100 {
            big.push_str(&format!("key_{i} = \"value_{i}\"\n"));
        }
        let out = profile_toml_reader(Cursor::new(big.as_bytes()), 64).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert_eq!(out.total_scalars, 0);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert!(matches!(
            out.shape.profile,
            ShapeProfile::Tree {
                root: ShapeNode::Object {
                    truncated: true,
                    ..
                },
                truncated: true
            }
        ));
    }

    /// Verifies malformed TOML fails cleanly without leaking sensitive values in the error message.
    #[test]
    fn profile_toml_malformed_error_does_not_leak_payload() {
        let bad = "api_key = \"SUPER_SECRET_KEY_88421\"\nbroken = [1, 2,\n";
        let err =
            profile_toml_reader(Cursor::new(bad.as_bytes()), TOML_SCAN_CAP_BYTES).unwrap_err();
        assert!(!err.to_string().contains("SUPER_SECRET_KEY_88421"));
    }

    /// Verifies `profile_toml` reads a regular file on disk cleanly.
    #[test]
    fn profile_toml_reads_regular_file_from_disk() {
        let path = crate::shape::io::canonical_temp_dir().join(format!(
            "glassbox_shape_toml_disk_{}.toml",
            std::process::id()
        ));
        std::fs::write(&path, b"[pkg]\nname = \"demo\"\nversion = 1\n").unwrap();
        let out = profile_toml(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(!out.shape.truncated);
        assert_eq!(out.total_scalars, 2);
    }
}

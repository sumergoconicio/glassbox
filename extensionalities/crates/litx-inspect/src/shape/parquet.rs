//! Module: glassbox-inspect Parquet Thrift footer shape profiler.
//! File: shape/parquet.rs.
//! Responsibility: Inspect Parquet file footers via bounded seeks into zero-content Table ShapeProfiles.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, ColumnShape, FieldEntry, LeafTelemetry, MAX_DEPTH,
    MAX_UNIQUE_NODES, MagnitudeBand, ShapeNode, ShapeProfile, ShapeResult, TabObjectKind, TabShape,
};
use crate::shape::io::{PARQUET_FOOTER_CAP_BYTES, SeekBudget, open_regular_readonly};
use parquet_format_safe::thrift::protocol::TCompactInputProtocol;
use parquet_format_safe::{
    ConvertedType, FieldRepetitionType, FileMetaData, LogicalType, SchemaElement, TimeUnit, Type,
};
use std::collections::BTreeMap;
use std::io::{Read, Seek};
use std::path::Path;

/// Magic bytes identifying a plain-footer Parquet file.
const PARQUET_MAGIC: &[u8; 4] = b"PAR1";
/// Magic bytes identifying an encrypted-footer Parquet file (explicitly unsupported).
const PARQUET_ENCRYPTED_MAGIC: &[u8; 4] = b"PARE";
/// Minimum valid Parquet file length in bytes (4-byte header + 4-byte footer length + 4-byte trailer).
const PARQUET_MIN_FILE_BYTES: u64 = 12;
/// Maximum number of seek operations permitted while reading Parquet header, trailer, and footer.
const PARQUET_MAX_SEEKS: usize = 8;
/// Maximum schema elements walked per Parquet footer.
const MAX_SCHEMA_ELEMENTS: usize = MAX_UNIQUE_NODES;

/// Structured output returned by the bounded Parquet Thrift footer profiler.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParquetShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) rows: u64,
    pub(crate) row_groups: u64,
    pub(crate) column_names: Vec<String>,
}

/// Profiles a Parquet file from disk by seeking only to its header, trailer, and Thrift footer.
///
/// Accepts a filesystem path. Opens the file read-only without following symlinks
/// via [`open_regular_readonly`] and delegates to [`profile_parquet_seeker`].
/// Returns [`ParquetShapeOutput`] or an error on I/O, magic, budget, or Thrift
/// decode failure. Never reads row-group data pages or retains payload values.
pub(crate) fn profile_parquet(
    path: &Path,
) -> Result<ParquetShapeOutput, Box<dyn std::error::Error>> {
    let (file, file_len) = open_regular_readonly(path)?;
    profile_parquet_seeker(file, file_len)
}

/// Profiles a Parquet stream from any `Read + Seek` source within strict byte and seek budgets.
///
/// Accepts a seekable reader and its declared `file_len`. Validates the 4-byte
/// header magic and 8-byte trailer magic (rejecting `PARE` encrypted footers),
/// reads the bounded Thrift footer at most once (`<= 4 MiB`), decodes
/// [`FileMetaData`], and projects both flat leaf columns and an optional nested
/// [`ShapeNode`] tree. Returns [`ParquetShapeOutput`] or an error on invalid
/// magic, oversized footer, budget violation, or malformed Thrift schema.
pub(crate) fn profile_parquet_seeker<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<ParquetShapeOutput, Box<dyn std::error::Error>> {
    let footer_bytes = read_parquet_footer(reader, file_len)?;
    let mut protocol = TCompactInputProtocol::new(&footer_bytes[..], PARQUET_FOOTER_CAP_BYTES);
    let metadata = FileMetaData::read_from_in_protocol(&mut protocol)
        .map_err(|err| format!("failed to decode Parquet Thrift footer: {err}"))?;
    build_parquet_shape_output(&metadata)
}

/// Reads and validates the Parquet header magic, trailer magic, and bounded Thrift footer bytes.
///
/// Accepts a seekable reader and `file_len`. Enforces a [`SeekBudget`] of
/// `PARQUET_FOOTER_CAP_BYTES + 12` bytes and 8 seeks. Returns the raw Thrift
/// footer bytes or an explicit error on truncated files, `PARE` encrypted
/// footers, corrupt magic, or out-of-bounds footer length.
fn read_parquet_footer<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if file_len < PARQUET_MIN_FILE_BYTES {
        return Err(format!(
            "Parquet file is too short ({file_len} bytes; minimum is {PARQUET_MIN_FILE_BYTES})"
        )
        .into());
    }

    let max_bytes = (PARQUET_FOOTER_CAP_BYTES as u64).saturating_add(PARQUET_MIN_FILE_BYTES);
    let mut budget = SeekBudget::new(reader, file_len, max_bytes, PARQUET_MAX_SEEKS);

    let mut header = [0u8; 4];
    budget.read_into_at(0, &mut header)?;
    validate_header_magic(&header)?;

    let mut trailer = [0u8; 8];
    budget.read_into_at(file_len - 8, &mut trailer)?;
    validate_footer_magic(&trailer[4..])?;

    let footer_len = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as usize;
    let max_in_file = file_len - PARQUET_MIN_FILE_BYTES;
    if footer_len == 0 || footer_len > PARQUET_FOOTER_CAP_BYTES || (footer_len as u64) > max_in_file
    {
        return Err(format!(
            "invalid or oversized Parquet footer length ({footer_len} bytes; cap is {PARQUET_FOOTER_CAP_BYTES})"
        )
        .into());
    }

    let footer_offset = file_len - 8 - (footer_len as u64);
    let footer = budget.read_exact_at(footer_offset, footer_len)?;
    Ok(footer)
}

/// Validates the 4-byte Parquet header magic, rejecting `PARE` encrypted footers explicitly.
///
/// Accepts the first 4 bytes of a Parquet file. Returns `Ok(())` for `PAR1`,
/// `"encrypted Parquet footer is unsupported"` for `PARE`, or
/// `"invalid Parquet header magic"` otherwise. Cannot panic.
fn validate_header_magic(magic: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if magic == PARQUET_ENCRYPTED_MAGIC {
        return Err("encrypted Parquet footer is unsupported".into());
    }
    if magic != PARQUET_MAGIC {
        return Err("invalid Parquet header magic".into());
    }
    Ok(())
}

/// Validates the 4-byte Parquet trailer magic, rejecting `PARE` encrypted footers explicitly.
///
/// Accepts the final 4 bytes of a Parquet file. Returns `Ok(())` for `PAR1`,
/// `"encrypted Parquet footer is unsupported"` for `PARE`, or
/// `"invalid Parquet footer magic"` otherwise. Cannot panic.
fn validate_footer_magic(magic: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if magic == PARQUET_ENCRYPTED_MAGIC {
        return Err("encrypted Parquet footer is unsupported".into());
    }
    if magic != PARQUET_MAGIC {
        return Err("invalid Parquet footer magic".into());
    }
    Ok(())
}

/// Mutable traversal state used while walking a flattened depth-first Parquet schema array.
struct SchemaWalkState<'a> {
    elements: &'a [SchemaElement],
    cursor: usize,
    visited: usize,
    rows: u64,
    has_nested: bool,
    columns: Vec<ColumnShape>,
    budget: AstBudget,
}

impl<'a> SchemaWalkState<'a> {
    /// Creates a new schema traversal state starting after the root element.
    ///
    /// Accepts the schema slice and total file row count. Returns a fresh
    /// [`SchemaWalkState`] initialized with default [`AstBudget`] caps.
    fn new(elements: &'a [SchemaElement], rows: u64) -> Self {
        Self {
            elements,
            cursor: 1,
            visited: 1,
            rows,
            has_nested: false,
            columns: Vec::new(),
            budget: AstBudget::new(),
        }
    }

    /// Consumes the next [`SchemaElement`] if within the element cap and slice bounds.
    ///
    /// Accepts `&mut self`. Returns `Ok(Some(elem))` on success, `Ok(None)` when
    /// `MAX_SCHEMA_ELEMENTS` is reached (recording [`CapHit::UniqueNodes`]), or
    /// `Err` if the schema array terminates before declared children are satisfied.
    fn next_element(&mut self) -> Result<Option<&'a SchemaElement>, Box<dyn std::error::Error>> {
        if self.visited >= MAX_SCHEMA_ELEMENTS {
            self.budget.record_cap(CapHit::UniqueNodes);
            return Ok(None);
        }
        let elem = self
            .elements
            .get(self.cursor)
            .ok_or("malformed Parquet schema: unexpected end of schema elements")?;
        self.cursor += 1;
        self.visited += 1;
        Ok(Some(elem))
    }
}

/// Converts decoded Parquet [`FileMetaData`] into [`ParquetShapeOutput`].
///
/// Accepts a decoded [`FileMetaData`] reference. Walks `metadata.schema` under
/// element, depth, and key-byte bounds to construct flat leaf [`ColumnShape`]
/// entries and an optional nested [`ShapeNode`] tree. Never reads column
/// statistics, key-value metadata, or data pages.
fn build_parquet_shape_output(
    metadata: &FileMetaData,
) -> Result<ParquetShapeOutput, Box<dyn std::error::Error>> {
    if metadata.schema.is_empty() {
        return Err("Parquet metadata contains an empty schema".into());
    }

    let rows = u64::try_from(metadata.num_rows).unwrap_or(0);
    let row_groups = metadata.row_groups.len() as u64;
    let root_elem = &metadata.schema[0];
    let root_children = parse_child_count(root_elem)?;

    let mut state = SchemaWalkState::new(&metadata.schema, rows);
    let mut field_order = Vec::new();
    let mut fields = BTreeMap::new();
    let mut path_segments = Vec::new();

    if root_elem.type_.is_some() && root_children == 0 {
        // Degenerate single-leaf schema without a wrapping message group.
        let col = build_leaf_column(&root_elem.name, root_elem, false);
        state.columns.push(col);
    } else {
        for _ in 0..root_children {
            let Some(child_elem) = state.next_element()? else {
                break;
            };
            let child_node =
                walk_schema_element(&mut state, child_elem, &mut path_segments, false, 1)?;
            if let Some(node) = child_node
                && state.budget.charge_key_bytes(child_elem.name.len())
            {
                let key = child_elem.name.clone();
                if !fields.contains_key(&key) {
                    field_order.push(key.clone());
                }
                fields.insert(
                    key,
                    FieldEntry {
                        presence_count: rows,
                        shape: node,
                    },
                );
            }
        }
    }

    let truncated = state.budget.truncated();
    let root = if state.has_nested {
        Some(ShapeNode::Object {
            field_order,
            fields,
            total_instances: rows,
            truncated,
        })
    } else {
        None
    };

    let column_names = state.columns.iter().map(|c| c.name.clone()).collect();
    let profile = ShapeProfile::Table {
        table: TabShape {
            name: None,
            object_kind: Some(TabObjectKind::File),
            visibility: None,
            rows: Some(rows),
            row_groups: Some(row_groups),
            column_count: state.columns.len(),
            columns: state.columns,
            root,
            truncated,
        },
        truncated,
    };

    Ok(ParquetShapeOutput {
        shape: ShapeResult::from_budget(profile, &state.budget),
        rows,
        row_groups,
        column_names,
    })
}

/// Recursively walks one Parquet [`SchemaElement`] (leaf or group) into leaf columns and a [`ShapeNode`].
///
/// Accepts traversal `state`, current `elem`, active dotted `path_segments`,
/// whether any ancestor group is optional/repeated (`ancestor_nullable`), and
/// 1-based nesting `depth`. Enforces `MAX_DEPTH` (`64`), `MAX_SCHEMA_ELEMENTS`,
/// and `MAX_RETAINED_KEY_BYTES`. Returns `Ok(Some(ShapeNode))` for retained
/// nodes, `Ok(None)` when truncated by a cap, or `Err` on malformed schema counts.
fn walk_schema_element<'a>(
    state: &mut SchemaWalkState<'a>,
    elem: &'a SchemaElement,
    path_segments: &mut Vec<&'a str>,
    ancestor_nullable: bool,
    depth: usize,
) -> Result<Option<ShapeNode>, Box<dyn std::error::Error>> {
    if depth > MAX_DEPTH {
        state.budget.record_cap(CapHit::MaxDepth);
        skip_subtree_elements(state, elem)?;
        return Ok(None);
    }

    let num_children = parse_child_count(elem)?;
    let is_repeated = elem.repetition_type == Some(FieldRepetitionType::REPEATED);
    let is_optional = elem.repetition_type == Some(FieldRepetitionType::OPTIONAL);
    let nullable_below = ancestor_nullable || is_optional || is_repeated;

    path_segments.push(elem.name.as_str());
    let result = if let Some(_phys) = elem.type_ {
        if num_children > 0 {
            path_segments.pop();
            return Err("malformed Parquet schema: primitive element declares children".into());
        }
        if is_repeated {
            state.has_nested = true;
        }
        let dotted_path = path_segments.join(".");
        let column = build_leaf_column(&dotted_path, elem, ancestor_nullable);
        let canonical = column.canonical_type;
        if state.budget.charge_key_bytes(dotted_path.len()) {
            state.columns.push(column);
        }
        let scalar = ShapeNode::Scalar {
            value_type: canonical,
            telemetry: metadata_leaf_telemetry(state.rows),
        };
        let node = if is_repeated {
            wrap_array_node(scalar, state.rows)
        } else {
            scalar
        };
        Ok(Some(node))
    } else {
        state.has_nested = true;
        let mut child_order = Vec::new();
        let mut child_fields = BTreeMap::new();
        let mut group_truncated = false;

        for _ in 0..num_children {
            let Some(child_elem) = state.next_element()? else {
                group_truncated = true;
                break;
            };
            match walk_schema_element(state, child_elem, path_segments, nullable_below, depth + 1)?
            {
                Some(child_node) if state.budget.charge_key_bytes(child_elem.name.len()) => {
                    let key = child_elem.name.clone();
                    if !child_fields.contains_key(&key) {
                        child_order.push(key.clone());
                    }
                    child_fields.insert(
                        key,
                        FieldEntry {
                            presence_count: state.rows,
                            shape: child_node,
                        },
                    );
                }
                _ => {
                    group_truncated = true;
                }
            }
        }

        let group_node = build_group_shape_node(
            elem,
            child_order,
            child_fields,
            state.rows,
            group_truncated,
            is_repeated,
        );
        Ok(Some(group_node))
    };
    path_segments.pop();
    result
}

/// Advances the schema cursor past all descendants of `elem` when `MAX_DEPTH` is exceeded.
///
/// Accepts traversal `state` and the over-depth root `elem`. Uses an explicit
/// stack so deeply nested malicious schemas never overflow the call stack.
/// Stops cleanly if `MAX_SCHEMA_ELEMENTS` is reached.
fn skip_subtree_elements<'a>(
    state: &mut SchemaWalkState<'a>,
    elem: &'a SchemaElement,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut remaining = parse_child_count(elem)?;
    while remaining > 0 {
        let Some(child) = state.next_element()? else {
            break;
        };
        remaining -= 1;
        remaining = remaining.saturating_add(parse_child_count(child)?);
    }
    Ok(())
}

/// Validates and extracts a non-negative `num_children` count from a [`SchemaElement`].
///
/// Accepts a [`SchemaElement`]. Returns `0` when `num_children` is `None`, or
/// `Err` if `num_children` is negative. Cannot panic.
fn parse_child_count(elem: &SchemaElement) -> Result<usize, Box<dyn std::error::Error>> {
    match elem.num_children {
        None => Ok(0),
        Some(n) if n >= 0 => Ok(n as usize),
        Some(n) => Err(format!("malformed Parquet schema: negative num_children ({n})").into()),
    }
}

/// Builds a [`ShapeNode`] for a Parquet group element (LIST, MAP, or struct/repeated group).
///
/// Accepts the group [`SchemaElement`], collected child field order/map, row
/// count, truncation flag, and repetition flag. Recognizes standard Parquet
/// `LIST` and `MAP` logical annotations and maps other groups to `Object`
/// (wrapped in `Array` when repeated). Cannot fail.
fn build_group_shape_node(
    elem: &SchemaElement,
    field_order: Vec<String>,
    fields: BTreeMap<String, FieldEntry>,
    rows: u64,
    truncated: bool,
    is_repeated: bool,
) -> ShapeNode {
    let is_list = matches!(elem.logical_type, Some(LogicalType::LIST(_)))
        || elem.converted_type == Some(ConvertedType::LIST);
    if is_list && fields.len() == 1 {
        let only_entry = fields.into_values().next().expect("len checked == 1");
        let element_shape = match only_entry.shape {
            ShapeNode::Array {
                element_shape: Some(inner),
                ..
            } => match *inner {
                ShapeNode::Object {
                    fields: mut inner_fields,
                    ..
                } if inner_fields.len() == 1 => inner_fields
                    .pop_first()
                    .map(|(_, entry)| entry.shape)
                    .unwrap_or_else(|| ShapeNode::Scalar {
                        value_type: CanonicalType::Null,
                        telemetry: metadata_leaf_telemetry(rows),
                    }),
                other => other,
            },
            other => other,
        };
        return wrap_array_node(element_shape, rows);
    }

    let is_map = matches!(elem.logical_type, Some(LogicalType::MAP(_)))
        || elem.converted_type == Some(ConvertedType::MAP);
    if is_map && fields.len() == 1 {
        let only_entry = fields.into_values().next().expect("len checked == 1");
        let value_shape = extract_parquet_map_value_shape(only_entry.shape, rows);
        return ShapeNode::Map {
            key_count: 0,
            value_shape: Box::new(value_shape),
            total_instances: rows,
        };
    }

    let obj = ShapeNode::Object {
        field_order,
        fields,
        total_instances: rows,
        truncated,
    };
    if is_repeated {
        wrap_array_node(obj, rows)
    } else {
        obj
    }
}

/// Extracts the value [`ShapeNode`] from a standard Parquet `MAP` repeated `key_value` child.
///
/// Accepts the child [`ShapeNode`] under a `MAP` group and total row count.
/// Unwraps `Array(Object { key, value })` into `value`'s shape when present;
/// otherwise retains the child shape directly. Cannot fail.
fn extract_parquet_map_value_shape(child: ShapeNode, rows: u64) -> ShapeNode {
    match child {
        ShapeNode::Array {
            element_shape: Some(inner),
            ..
        } => match *inner {
            ShapeNode::Object { mut fields, .. } => {
                if let Some(val_entry) = fields.remove("value") {
                    val_entry.shape
                } else {
                    ShapeNode::Object {
                        field_order: fields.keys().cloned().collect(),
                        fields,
                        total_instances: rows,
                        truncated: false,
                    }
                }
            }
            other => other,
        },
        other => other,
    }
}

/// Wraps an element [`ShapeNode`] inside a metadata-only [`ShapeNode::Array`].
///
/// Accepts the element shape and row count. Returns a [`ShapeNode::Array`] with
/// zero observed element lengths (metadata-only) and `total_instances = rows`.
fn wrap_array_node(element: ShapeNode, rows: u64) -> ShapeNode {
    ShapeNode::Array {
        element_count: 0,
        min_length: 0,
        max_length: 0,
        element_shape: Some(Box::new(element)),
        total_instances: rows,
    }
}

/// Creates zero-byte metadata-only [`LeafTelemetry`] carrying the Parquet file row count.
///
/// Accepts `rows` from `FileMetaData::num_rows`. Returns [`LeafTelemetry`] with
/// `count = rows`, zero byte-length stats, and `MagnitudeBand::Short`. Cannot fail.
fn metadata_leaf_telemetry(rows: u64) -> LeafTelemetry {
    LeafTelemetry {
        count: rows,
        null_count: 0,
        min_bytes: 0,
        max_bytes: 0,
        median_bytes: 0,
        magnitude: MagnitudeBand::Short,
    }
}

/// Builds a flat leaf [`ColumnShape`] from a primitive Parquet [`SchemaElement`].
///
/// Accepts the dotted leaf path, [`SchemaElement`], and whether any ancestor
/// group is nullable/repeated. Maps physical type, logical/converted type,
/// nullability, and canonical type without attaching row-level telemetry.
fn build_leaf_column(
    dotted_path: &str,
    elem: &SchemaElement,
    ancestor_nullable: bool,
) -> ColumnShape {
    let phys = elem.type_.unwrap_or(Type(-1));
    let physical_type = Some(physical_type_name(phys).to_owned());
    let logical_type = format_logical_type(elem);
    let canonical_type = map_canonical_type(phys, elem);
    let nullable = match elem.repetition_type {
        Some(FieldRepetitionType::REQUIRED) => Some(ancestor_nullable),
        Some(FieldRepetitionType::OPTIONAL) | Some(FieldRepetitionType::REPEATED) => Some(true),
        _ => None,
    };

    ColumnShape {
        name: dotted_path.to_owned(),
        canonical_type,
        physical_type,
        logical_type,
        nullable,
        telemetry: None,
    }
}

/// Maps a Parquet physical [`Type`] constant to its canonical uppercase wire name.
///
/// Accepts a [`Type`]. Returns the Parquet specification name or `"UNKNOWN"`.
/// Cannot fail.
fn physical_type_name(phys: Type) -> &'static str {
    match phys {
        Type::BOOLEAN => "BOOLEAN",
        Type::INT32 => "INT32",
        Type::INT64 => "INT64",
        Type::INT96 => "INT96",
        Type::FLOAT => "FLOAT",
        Type::DOUBLE => "DOUBLE",
        Type::BYTE_ARRAY => "BYTE_ARRAY",
        Type::FIXED_LEN_BYTE_ARRAY => "FIXED_LEN_BYTE_ARRAY",
        _ => "UNKNOWN",
    }
}

/// Formats the Parquet logical type string from `logical_type` (preferred) or deprecated `converted_type`.
///
/// Accepts a [`SchemaElement`]. Returns a content-free descriptive type string
/// such as `"STRING"`, `"DECIMAL(10,2)"`, `"DATE"`, or `"TIMESTAMP(MICROS,utc=true)"`,
/// or `None` when no logical or converted annotation is present.
fn format_logical_type(elem: &SchemaElement) -> Option<String> {
    if let Some(logical) = &elem.logical_type {
        return Some(match logical {
            LogicalType::STRING(_) => "STRING".to_owned(),
            LogicalType::MAP(_) => "MAP".to_owned(),
            LogicalType::LIST(_) => "LIST".to_owned(),
            LogicalType::ENUM(_) => "ENUM".to_owned(),
            LogicalType::DECIMAL(d) => format!("DECIMAL({},{})", d.precision, d.scale),
            LogicalType::DATE(_) => "DATE".to_owned(),
            LogicalType::TIME(t) => format!(
                "TIME({},utc={})",
                time_unit_name(&t.unit),
                t.is_adjusted_to_u_t_c
            ),
            LogicalType::TIMESTAMP(ts) => format!(
                "TIMESTAMP({},utc={})",
                time_unit_name(&ts.unit),
                ts.is_adjusted_to_u_t_c
            ),
            LogicalType::INTEGER(int) => format!(
                "INT({},{})",
                int.bit_width,
                if int.is_signed { "signed" } else { "unsigned" }
            ),
            LogicalType::UNKNOWN(_) => "UNKNOWN".to_owned(),
            LogicalType::JSON(_) => "JSON".to_owned(),
            LogicalType::BSON(_) => "BSON".to_owned(),
            LogicalType::UUID(_) => "UUID".to_owned(),
        });
    }

    elem.converted_type.and_then(|converted| match converted {
        ConvertedType::UTF8 => Some("UTF8".to_owned()),
        ConvertedType::MAP => Some("MAP".to_owned()),
        ConvertedType::MAP_KEY_VALUE => Some("MAP_KEY_VALUE".to_owned()),
        ConvertedType::LIST => Some("LIST".to_owned()),
        ConvertedType::ENUM => Some("ENUM".to_owned()),
        ConvertedType::DECIMAL => match (elem.precision, elem.scale) {
            (Some(p), Some(s)) => Some(format!("DECIMAL({p},{s})")),
            _ => Some("DECIMAL".to_owned()),
        },
        ConvertedType::DATE => Some("DATE".to_owned()),
        ConvertedType::TIME_MILLIS => Some("TIME_MILLIS".to_owned()),
        ConvertedType::TIME_MICROS => Some("TIME_MICROS".to_owned()),
        ConvertedType::TIMESTAMP_MILLIS => Some("TIMESTAMP_MILLIS".to_owned()),
        ConvertedType::TIMESTAMP_MICROS => Some("TIMESTAMP_MICROS".to_owned()),
        ConvertedType::UINT_8 => Some("UINT_8".to_owned()),
        ConvertedType::UINT_16 => Some("UINT_16".to_owned()),
        ConvertedType::UINT_32 => Some("UINT_32".to_owned()),
        ConvertedType::UINT_64 => Some("UINT_64".to_owned()),
        ConvertedType::INT_8 => Some("INT_8".to_owned()),
        ConvertedType::INT_16 => Some("INT_16".to_owned()),
        ConvertedType::INT_32 => Some("INT_32".to_owned()),
        ConvertedType::INT_64 => Some("INT_64".to_owned()),
        ConvertedType::JSON => Some("JSON".to_owned()),
        ConvertedType::BSON => Some("BSON".to_owned()),
        ConvertedType::INTERVAL => Some("INTERVAL".to_owned()),
        _ => None,
    })
}

/// Returns the canonical unit label for a Parquet [`TimeUnit`].
///
/// Accepts a [`TimeUnit`] reference. Returns `"MILLIS"`, `"MICROS"`, or `"NANOS"`.
fn time_unit_name(unit: &TimeUnit) -> &'static str {
    match unit {
        TimeUnit::MILLIS(_) => "MILLIS",
        TimeUnit::MICROS(_) => "MICROS",
        TimeUnit::NANOS(_) => "NANOS",
    }
}

/// Maps a Parquet physical [`Type`] and optional logical/converted annotation to [`CanonicalType`].
///
/// Accepts the physical [`Type`] and full [`SchemaElement`]. Maps:
/// - `BOOLEAN` -> `Boolean`
/// - `INT32|INT64|INT96` -> `Float` when annotated `DECIMAL`, else `Integer`
/// - `FLOAT|DOUBLE` -> `Float`
/// - `BYTE_ARRAY|FIXED_LEN_BYTE_ARRAY` -> `Float` when annotated `DECIMAL`, else `String`
/// - Unknown types -> `Mixed`.
fn map_canonical_type(phys: Type, elem: &SchemaElement) -> CanonicalType {
    let is_decimal = matches!(elem.logical_type, Some(LogicalType::DECIMAL(_)))
        || elem.converted_type == Some(ConvertedType::DECIMAL);

    match phys {
        Type::BOOLEAN => CanonicalType::Boolean,
        Type::INT32 | Type::INT64 | Type::INT96 => {
            if is_decimal {
                CanonicalType::Float
            } else {
                CanonicalType::Integer
            }
        }
        Type::FLOAT | Type::DOUBLE => CanonicalType::Float,
        Type::BYTE_ARRAY | Type::FIXED_LEN_BYTE_ARRAY => {
            if is_decimal {
                CanonicalType::Float
            } else {
                CanonicalType::String
            }
        }
        _ => CanonicalType::Mixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet_reader::data_type::{BoolType, ByteArray, ByteArrayType, DoubleType, Int64Type};
    use parquet_reader::file::properties::WriterProperties;
    use parquet_reader::file::writer::SerializedFileWriter;
    use parquet_reader::schema::parser::parse_message_type;
    use std::cell::RefCell;
    use std::io::{self, Cursor, SeekFrom};
    use std::rc::Rc;
    use std::sync::Arc;

    /// Shared log of byte spans `(start, end)` read by [`TrackedCursor`].
    type SpanLog = Rc<RefCell<Vec<(u64, u64)>>>;
    /// Shared counter of total bytes read by [`TrackedCursor`].
    type ByteCounter = Rc<RefCell<u64>>;

    /// Instrumented `Read + Seek` wrapper recording every read byte span `(start, end)` and total bytes.
    struct TrackedCursor {
        inner: Cursor<Vec<u8>>,
        spans: SpanLog,
        total_bytes: ByteCounter,
    }

    impl TrackedCursor {
        /// Creates a tracked cursor over `bytes` with shared span and byte counters.
        fn new(bytes: Vec<u8>) -> (Self, SpanLog, ByteCounter) {
            let spans = Rc::new(RefCell::new(Vec::new()));
            let total_bytes = Rc::new(RefCell::new(0));
            (
                Self {
                    inner: Cursor::new(bytes),
                    spans: Rc::clone(&spans),
                    total_bytes: Rc::clone(&total_bytes),
                },
                spans,
                total_bytes,
            )
        }
    }

    impl Read for TrackedCursor {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                let end = start + n as u64;
                self.spans.borrow_mut().push((start, end));
                *self.total_bytes.borrow_mut() += n as u64;
            }
            Ok(n)
        }
    }

    impl Seek for TrackedCursor {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    /// Generates a flat multi-row-group Parquet buffer with sentinel payload values that must never leak.
    fn build_flat_parquet_bytes() -> Vec<u8> {
        let schema_str = "
            message flat_records {
                REQUIRED INT64 id;
                OPTIONAL BYTE_ARRAY label (UTF8);
                REQUIRED DOUBLE score;
                OPTIONAL BOOLEAN active;
                OPTIONAL INT64 amount (DECIMAL(10, 2));
            }
        ";
        let schema = Arc::new(parse_message_type(schema_str).unwrap());
        let mut buf = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut buf, schema, Arc::new(WriterProperties::default()))
                    .unwrap();

            // Write two row groups (total 5 rows) with unique sentinel strings.
            for batch in [
                (
                    &[1_i64, 2, 3][..],
                    &["SENTINEL_PARQUET_ALPHA", "SENTINEL_PARQUET_BETA"][..],
                ),
                (&[4_i64, 5][..], &["SENTINEL_PARQUET_GAMMA"][..]),
            ] {
                let mut rg = writer.next_row_group().unwrap();

                let mut col0 = rg.next_column().unwrap().unwrap();
                col0.typed::<Int64Type>()
                    .write_batch(batch.0, None, None)
                    .unwrap();
                col0.close().unwrap();

                let mut col1 = rg.next_column().unwrap().unwrap();
                let vals: Vec<ByteArray> = batch.1.iter().map(|s| ByteArray::from(*s)).collect();
                let def_levels: Vec<i16> = (0..batch.0.len())
                    .map(|i| if i < vals.len() { 1 } else { 0 })
                    .collect();
                col1.typed::<ByteArrayType>()
                    .write_batch(&vals, Some(&def_levels), None)
                    .unwrap();
                col1.close().unwrap();

                let mut col2 = rg.next_column().unwrap().unwrap();
                let scores: Vec<f64> = batch.0.iter().map(|&v| v as f64 + 0.5).collect();
                col2.typed::<DoubleType>()
                    .write_batch(&scores, None, None)
                    .unwrap();
                col2.close().unwrap();

                let mut col3 = rg.next_column().unwrap().unwrap();
                let flags: Vec<bool> = batch.0.iter().map(|&v| v % 2 == 0).collect();
                let flag_defs = vec![1_i16; batch.0.len()];
                col3.typed::<BoolType>()
                    .write_batch(&flags, Some(&flag_defs), None)
                    .unwrap();
                col3.close().unwrap();

                let mut col4 = rg.next_column().unwrap().unwrap();
                let decs: Vec<i64> = batch.0.iter().map(|&v| v * 100).collect();
                let dec_defs = vec![1_i16; batch.0.len()];
                col4.typed::<Int64Type>()
                    .write_batch(&decs, Some(&dec_defs), None)
                    .unwrap();
                col4.close().unwrap();

                rg.close().unwrap();
            }

            writer.close().unwrap();
        }
        buf
    }

    /// Generates a nested Parquet buffer containing a struct group and a 3-level LIST column.
    fn build_nested_parquet_bytes() -> Vec<u8> {
        let schema_str = "
            message nested_records {
                REQUIRED INT64 id;
                OPTIONAL GROUP profile {
                    REQUIRED BYTE_ARRAY city (STRING);
                    OPTIONAL DOUBLE rating;
                }
                OPTIONAL GROUP tags (LIST) {
                    REPEATED GROUP list {
                        OPTIONAL BYTE_ARRAY element (UTF8);
                    }
                }
            }
        ";
        let schema = Arc::new(parse_message_type(schema_str).unwrap());
        let mut buf = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut buf, schema, Arc::new(WriterProperties::default()))
                    .unwrap();

            let mut rg = writer.next_row_group().unwrap();

            let mut col0 = rg.next_column().unwrap().unwrap();
            col0.typed::<Int64Type>()
                .write_batch(&[10, 20], None, None)
                .unwrap();
            col0.close().unwrap();

            let mut col1 = rg.next_column().unwrap().unwrap();
            let cities = vec![ByteArray::from("SENTINEL_CITY_ONE")];
            col1.typed::<ByteArrayType>()
                .write_batch(&cities, Some(&[1, 0]), None)
                .unwrap();
            col1.close().unwrap();

            let mut col2 = rg.next_column().unwrap().unwrap();
            col2.typed::<DoubleType>()
                .write_batch(&[4.5], Some(&[2, 0]), None)
                .unwrap();
            col2.close().unwrap();

            let mut col3 = rg.next_column().unwrap().unwrap();
            let tag_vals = vec![
                ByteArray::from("SENTINEL_TAG_A"),
                ByteArray::from("SENTINEL_TAG_B"),
            ];
            col3.typed::<ByteArrayType>()
                .write_batch(&tag_vals, Some(&[3, 3, 0]), Some(&[0, 1, 0]))
                .unwrap();
            col3.close().unwrap();

            rg.close().unwrap();
            writer.close().unwrap();
        }
        buf
    }

    /// Verifies flat Parquet profiling extracts exact rows, row groups, columns, and touches ONLY header+trailer+footer.
    #[test]
    fn profile_flat_parquet_reads_only_footer_and_emits_zero_content() {
        let bytes = build_flat_parquet_bytes();
        let file_len = bytes.len() as u64;
        let footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap()) as u64;

        let (tracked, spans, total_bytes) = TrackedCursor::new(bytes);
        let out = profile_parquet_seeker(tracked, file_len).unwrap();

        // SeekBudget must have read strictly 4 (header) + 8 (trailer) + footer_len bytes.
        assert_eq!(*total_bytes.borrow(), footer_len + 12);
        for &(start, end) in spans.borrow().iter() {
            assert!(
                (start == 0 && end == 4) || start >= file_len - 8 - footer_len,
                "unexpected read span [{start}..{end}) in file of length {file_len}"
            );
        }

        assert_eq!(out.rows, 5);
        assert_eq!(out.row_groups, 2);
        assert_eq!(
            out.column_names,
            vec!["id", "label", "score", "active", "amount"]
        );
        assert!(!out.shape.truncated);

        match &out.shape.profile {
            ShapeProfile::Table { table, truncated } => {
                assert!(!truncated);
                assert_eq!(table.object_kind, Some(TabObjectKind::File));
                assert_eq!(table.rows, Some(5));
                assert_eq!(table.row_groups, Some(2));
                assert_eq!(table.column_count, 5);
                assert!(table.root.is_none());

                assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
                assert_eq!(table.columns[0].physical_type.as_deref(), Some("INT64"));
                assert_eq!(table.columns[0].nullable, Some(false));

                assert_eq!(table.columns[1].canonical_type, CanonicalType::String);
                assert_eq!(
                    table.columns[1].physical_type.as_deref(),
                    Some("BYTE_ARRAY")
                );
                assert_eq!(table.columns[1].logical_type.as_deref(), Some("UTF8"));
                assert_eq!(table.columns[1].nullable, Some(true));

                assert_eq!(table.columns[2].canonical_type, CanonicalType::Float);
                assert_eq!(table.columns[3].canonical_type, CanonicalType::Boolean);
                assert_eq!(table.columns[4].canonical_type, CanonicalType::Float);
                assert_eq!(
                    table.columns[4].logical_type.as_deref(),
                    Some("DECIMAL(10,2)")
                );
            }
            other => panic!("expected ShapeProfile::Table, got {other:?}"),
        }

        // Zero sentinel values may leak into serialized shape output.
        let json = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!json.contains("SENTINEL_PARQUET_"));
    }

    /// Verifies nested Parquet schemas emit both dotted leaf columns and a nested `root` AST.
    #[test]
    fn profile_nested_parquet_builds_dotted_columns_and_nested_root() {
        let bytes = build_nested_parquet_bytes();
        let file_len = bytes.len() as u64;
        let out = profile_parquet_seeker(Cursor::new(bytes), file_len).unwrap();

        assert_eq!(out.rows, 2);
        assert_eq!(out.row_groups, 1);
        assert_eq!(
            out.column_names,
            vec!["id", "profile.city", "profile.rating", "tags.list.element"]
        );

        match &out.shape.profile {
            ShapeProfile::Table { table, .. } => {
                assert_eq!(table.column_count, 4);
                // Leaf inside OPTIONAL group `profile` is nullable even though `city` is REQUIRED.
                assert_eq!(table.columns[1].nullable, Some(true));
                assert_eq!(table.columns[1].logical_type.as_deref(), Some("STRING"));
                let root = table.root.as_ref().expect("nested schema must emit root");
                match root {
                    ShapeNode::Object {
                        field_order,
                        fields,
                        total_instances,
                        ..
                    } => {
                        assert_eq!(*total_instances, 2);
                        assert_eq!(field_order, &vec!["id", "profile", "tags"]);
                        assert!(matches!(fields["profile"].shape, ShapeNode::Object { .. }));
                        assert!(matches!(fields["tags"].shape, ShapeNode::Array { .. }));
                    }
                    other => panic!("expected Object root, got {other:?}"),
                }
            }
            other => panic!("expected ShapeProfile::Table, got {other:?}"),
        }

        let json = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!json.contains("SENTINEL_"));
    }

    /// Verifies `profile_parquet` works end-to-end on a regular file on disk.
    #[test]
    fn profile_parquet_reads_regular_file_from_disk() {
        let dir = crate::shape::io::canonical_temp_dir().join(format!(
            "glassbox_shape_parquet_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.parquet");
        std::fs::write(&path, build_flat_parquet_bytes()).unwrap();

        let out = profile_parquet(&path).unwrap();
        assert_eq!(out.rows, 5);
        assert_eq!(out.row_groups, 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// Verifies `PARE` encrypted footers, corrupt magic, oversized footers, and truncated files fail cleanly.
    #[test]
    fn profile_parquet_rejects_encrypted_corrupt_oversized_and_truncated_inputs() {
        // Truncated (< 12 bytes).
        let short = b"PAR1PAR1".to_vec();
        let err = profile_parquet_seeker(Cursor::new(short.clone()), short.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("too short"), "unexpected error: {err}");

        // PARE encrypted header.
        let mut pare_head = b"PARE".to_vec();
        pare_head.extend_from_slice(&[0u8; 4]);
        pare_head.extend_from_slice(b"PARE");
        let err = profile_parquet_seeker(Cursor::new(pare_head.clone()), pare_head.len() as u64)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "encrypted Parquet footer is unsupported");

        // PARE encrypted trailer with PAR1 header.
        let mut pare_tail = b"PAR1".to_vec();
        pare_tail.extend_from_slice(&4u32.to_le_bytes());
        pare_tail.extend_from_slice(b"PARE");
        let err = profile_parquet_seeker(Cursor::new(pare_tail.clone()), pare_tail.len() as u64)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "encrypted Parquet footer is unsupported");

        // Corrupt header magic.
        let mut bad_head = b"NOPE".to_vec();
        bad_head.extend_from_slice(&4u32.to_le_bytes());
        bad_head.extend_from_slice(b"PAR1");
        let err = profile_parquet_seeker(Cursor::new(bad_head.clone()), bad_head.len() as u64)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "invalid Parquet header magic");

        // Corrupt footer magic.
        let mut bad_tail = b"PAR1".to_vec();
        bad_tail.extend_from_slice(&4u32.to_le_bytes());
        bad_tail.extend_from_slice(b"NOPE");
        let err = profile_parquet_seeker(Cursor::new(bad_tail.clone()), bad_tail.len() as u64)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "invalid Parquet footer magic");

        // Oversized footer length (> 4 MiB).
        let oversized_len = (PARQUET_FOOTER_CAP_BYTES as u32) + 1;
        let mut oversized = b"PAR1".to_vec();
        oversized.extend_from_slice(&oversized_len.to_le_bytes());
        oversized.extend_from_slice(b"PAR1");
        let err = profile_parquet_seeker(Cursor::new(oversized.clone()), oversized.len() as u64)
            .unwrap_err()
            .to_string();
        assert!(err.contains("oversized"), "unexpected error: {err}");
    }
}

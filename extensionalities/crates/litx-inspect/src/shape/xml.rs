//! Module: glassbox-inspect XML structural AST shape profiler.
//! File: shape/xml.rs.
//! Responsibility: Project bounded XmlProfile trees into zero-content ShapeProfile::Tree ASTs with @attr and #text nodes.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, FieldEntry, LeafTelemetry, MagnitudeBand, ShapeNode,
    ShapeProfile, ShapeResult,
};
use crate::xml_profile::XmlProfile;
use std::collections::{BTreeMap, HashSet};

/// Synthetic object key used when an XML element carries both attributes/children and text content.
const TEXT_FIELD_KEY: &str = "#text";

/// Projects an already-computed bounded [`XmlProfile`] into a zero-content [`ShapeProfile::Tree`].
///
/// Accepts a reference to a validated [`XmlProfile`]. Walks `profile.paths`
/// recursively from `profile.root_path_id` under [`AstBudget::for_xml`]
/// (`XML_MAX_DEPTH = 128`, `16,384` unique nodes, `1 MiB` retained key bytes,
/// and `1,024` object keys). Namespaced element and attribute names render with
/// the `ns{idx}:local` prefix convention matching `xml_profile.rs`; attributes
/// appear under deterministic `@attr` keys; repeated child elements
/// (`max_occurs > 1`) wrap their element shape in [`ShapeNode::Array`]; and
/// text-only leaf elements project to [`ShapeNode::Scalar`] (`CanonicalType::String`)
/// while mixed elements emit a `#text` field. Never reads document values,
/// performs no I/O, and never panics even on synthetic or cyclic inputs.
pub(crate) fn project_xml_profile(profile: &XmlProfile) -> ShapeResult {
    let mut budget = AstBudget::for_xml();
    if profile.paths.is_empty() || profile.root_path_id >= profile.paths.len() {
        return ShapeResult::complete(ShapeProfile::Tree {
            root: empty_xml_object(0, false),
            truncated: false,
        });
    }

    let children_by_parent = build_children_index(profile);
    let root_path = &profile.paths[profile.root_path_id];
    let root_name = format_xml_name(profile, root_path.name_id);

    let mut fields = BTreeMap::new();
    let mut field_order = Vec::new();
    let mut root_truncated = false;

    if budget.charge_node() && budget.charge_key_bytes(root_name.len()) {
        let mut visiting = HashSet::new();
        match project_element(
            profile,
            &children_by_parent,
            profile.root_path_id,
            1,
            &mut visiting,
            &mut budget,
        ) {
            Some(root_elem_shape) => {
                field_order.push(root_name.clone());
                fields.insert(
                    root_name,
                    FieldEntry {
                        presence_count: root_path.count.max(1),
                        shape: root_elem_shape,
                    },
                );
            }
            None => {
                budget.release_key_bytes(root_name.len());
                root_truncated = true;
            }
        }
    } else {
        root_truncated = true;
    }

    let truncated = root_truncated || budget.truncated();
    let root = ShapeNode::Object {
        field_order,
        fields,
        total_instances: 1,
        truncated,
    };
    ShapeResult::from_budget(ShapeProfile::Tree { root, truncated }, &budget)
}

/// Builds a parent-to-children adjacency index over `profile.paths` in document discovery order.
///
/// Accepts a reference to [`XmlProfile`]. Returns a `Vec<Vec<usize>>` indexed by
/// path position containing valid child indices while ignoring self-loops or
/// out-of-bounds parent references. Performs no I/O and cannot fail.
fn build_children_index(profile: &XmlProfile) -> Vec<Vec<usize>> {
    let len = profile.paths.len();
    let mut children = vec![Vec::new(); len];
    for (idx, path) in profile.paths.iter().enumerate() {
        if let Some(parent_id) = path.parent_id
            && parent_id < len
            && parent_id != idx
        {
            children[parent_id].push(idx);
        }
    }
    children
}

/// Formats an interned XML element or attribute name using `ns{idx}:local` when namespaced.
///
/// Accepts the [`XmlProfile`] dictionary and a `name_id`. Returns the bare
/// local name when unnamespaced, `ns{idx}:local` when bound to a namespace
/// index, or `"unknown"` if `name_id` is out of bounds. Cannot fail.
fn format_xml_name(profile: &XmlProfile, name_id: usize) -> String {
    match profile.names.get(name_id) {
        Some(name) => match name.namespace {
            Some(ns_idx) => format!("ns{ns_idx}:{}", name.local),
            None => name.local.clone(),
        },
        None => "unknown".to_owned(),
    }
}

/// Builds zero-content [`LeafTelemetry`] from observed XML occurrence counts.
///
/// Accepts total `count` and `null_count` (instances without text). Byte lengths
/// stay zero because [`XmlProfile`] never retains text or attribute values.
/// Performs no I/O and cannot fail.
fn xml_leaf_telemetry(count: u64, null_count: u64) -> LeafTelemetry {
    LeafTelemetry {
        count,
        null_count,
        min_bytes: 0,
        max_bytes: 0,
        median_bytes: 0,
        magnitude: MagnitudeBand::Short,
    }
}

/// Creates an empty [`ShapeNode::Object`] with the given `total_instances` and `truncated` flag.
///
/// Accepts `total_instances` and `truncated`. Returns an empty object node.
/// Performs no I/O and cannot fail.
fn empty_xml_object(total_instances: u64, truncated: bool) -> ShapeNode {
    ShapeNode::Object {
        field_order: Vec::new(),
        fields: BTreeMap::new(),
        total_instances,
        truncated,
    }
}

/// Recursively projects one XML path node into a bounded [`ShapeNode`].
///
/// Accepts the profile, parent-to-child adjacency table, target `path_idx`,
/// 1-based `depth`, active ancestor cycle guard `visiting`, and shared
/// [`AstBudget`]. Returns `Some(ShapeNode)` when the element fits within depth
/// and node budgets, or `None` when a cap or cycle stops projection. Cannot fail.
fn project_element(
    profile: &XmlProfile,
    children_by_parent: &[Vec<usize>],
    path_idx: usize,
    depth: usize,
    visiting: &mut HashSet<usize>,
    budget: &mut AstBudget,
) -> Option<ShapeNode> {
    if !budget.check_depth(depth) {
        return None;
    }
    if !visiting.insert(path_idx) {
        budget.record_cap(CapHit::MaxDepth);
        return None;
    }
    if !budget.charge_node() {
        visiting.remove(&path_idx);
        return None;
    }

    let path = &profile.paths[path_idx];
    let children = &children_by_parent[path_idx];

    if path.attributes.is_empty() && children.is_empty() {
        visiting.remove(&path_idx);
        if path.text_instances > 0 {
            let null_count = path.count.saturating_sub(path.text_instances);
            return Some(ShapeNode::Scalar {
                value_type: CanonicalType::String,
                telemetry: xml_leaf_telemetry(path.count, null_count),
            });
        }
        return Some(empty_xml_object(path.count, false));
    }

    let mut field_order = Vec::new();
    let mut fields: BTreeMap<String, FieldEntry> = BTreeMap::new();
    let mut obj_truncated = false;

    // Emit attributes first in deterministic sorted `@attr` order.
    let mut attrs: Vec<(String, u64)> = path
        .attributes
        .iter()
        .map(|(&attr_name_id, &attr_count)| {
            (
                format!("@{}", format_xml_name(profile, attr_name_id)),
                attr_count,
            )
        })
        .collect();
    attrs.sort_by(|a, b| a.0.cmp(&b.0));

    for (attr_key, attr_count) in attrs {
        if fields.contains_key(&attr_key) {
            continue;
        }
        if fields.len() >= budget.max_object_keys {
            budget.record_cap(CapHit::ObjectKeyCap);
            obj_truncated = true;
            break;
        }
        if !budget.charge_key_bytes(attr_key.len()) {
            obj_truncated = true;
            continue;
        }
        if !budget.charge_node() {
            budget.release_key_bytes(attr_key.len());
            obj_truncated = true;
            continue;
        }
        field_order.push(attr_key.clone());
        fields.insert(
            attr_key,
            FieldEntry {
                presence_count: attr_count,
                shape: ShapeNode::Scalar {
                    value_type: CanonicalType::String,
                    telemetry: xml_leaf_telemetry(attr_count, 0),
                },
            },
        );
    }

    // Emit child elements in document discovery order.
    for &child_idx in children {
        let child_path = &profile.paths[child_idx];
        let child_key = format_xml_name(profile, child_path.name_id);
        if fields.contains_key(&child_key) {
            continue;
        }
        if fields.len() >= budget.max_object_keys {
            budget.record_cap(CapHit::ObjectKeyCap);
            obj_truncated = true;
            break;
        }
        if !budget.charge_key_bytes(child_key.len()) {
            obj_truncated = true;
            continue;
        }

        if child_path.max_occurs > 1 {
            if !budget.charge_node() {
                budget.release_key_bytes(child_key.len());
                obj_truncated = true;
                continue;
            }
            let elem_shape = project_element(
                profile,
                children_by_parent,
                child_idx,
                depth + 1,
                visiting,
                budget,
            );
            if elem_shape.is_none() {
                obj_truncated = true;
            }
            let min_length = if child_path.min_occurs == u64::MAX {
                0
            } else {
                child_path.min_occurs
            };
            let parents_seen = if child_path.parents_seen > 0 {
                child_path.parents_seen
            } else {
                path.count.max(1)
            };
            let array_node = ShapeNode::Array {
                element_count: child_path.count,
                min_length,
                max_length: child_path.max_occurs,
                element_shape: elem_shape.map(Box::new),
                total_instances: parents_seen,
            };
            field_order.push(child_key.clone());
            fields.insert(
                child_key,
                FieldEntry {
                    presence_count: parents_seen,
                    shape: array_node,
                },
            );
        } else {
            let Some(child_shape) = project_element(
                profile,
                children_by_parent,
                child_idx,
                depth + 1,
                visiting,
                budget,
            ) else {
                budget.release_key_bytes(child_key.len());
                obj_truncated = true;
                continue;
            };
            let presence_count = single_child_presence(child_path);
            field_order.push(child_key.clone());
            fields.insert(
                child_key,
                FieldEntry {
                    presence_count,
                    shape: child_shape,
                },
            );
        }
    }

    // Emit `#text` when an element with attributes or children also carries text content.
    if path.text_instances > 0 && !fields.contains_key(TEXT_FIELD_KEY) {
        if fields.len() >= budget.max_object_keys {
            budget.record_cap(CapHit::ObjectKeyCap);
            obj_truncated = true;
        } else if budget.charge_key_bytes(TEXT_FIELD_KEY.len()) {
            if budget.charge_node() {
                field_order.push(TEXT_FIELD_KEY.to_owned());
                fields.insert(
                    TEXT_FIELD_KEY.to_owned(),
                    FieldEntry {
                        presence_count: path.text_instances,
                        shape: ShapeNode::Scalar {
                            value_type: CanonicalType::String,
                            telemetry: xml_leaf_telemetry(path.text_instances, 0),
                        },
                    },
                );
            } else {
                budget.release_key_bytes(TEXT_FIELD_KEY.len());
                obj_truncated = true;
            }
        } else {
            obj_truncated = true;
        }
    }

    visiting.remove(&path_idx);
    Some(ShapeNode::Object {
        field_order,
        fields,
        total_instances: path.count,
        truncated: obj_truncated,
    })
}

/// Computes `presence_count` for a non-repeated child element (`max_occurs <= 1`).
///
/// Accepts a reference to [`crate::xml_profile::XmlPath`]. When `min_occurs == 0`
/// (optional child) and `count > 0`, returns `count` clamped to `parents_seen`
/// (the exact number of parent instances carrying the child); otherwise returns
/// `parents_seen` when non-zero, falling back to `count.max(1)`. Cannot fail.
fn single_child_presence(child_path: &crate::xml_profile::XmlPath) -> u64 {
    if child_path.min_occurs == 0 && child_path.count > 0 && child_path.parents_seen > 0 {
        child_path.count.min(child_path.parents_seen)
    } else if child_path.parents_seen > 0 {
        child_path.parents_seen
    } else {
        child_path.count.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xml_profile::metadata as xml_metadata;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Allocates a unique temporary file path for synthetic XML fixture tests.
    fn temp_xml_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        crate::shape::io::canonical_temp_dir().join(format!(
            "glassbox_shape_xml_{}_{}_{}.xml",
            tag,
            std::process::id(),
            id
        ))
    }

    /// Verifies namespaced elements, `@attr` keys, repeated children as `Array`,
    /// mixed `#text` elements, and zero sentinel payload leakage.
    #[test]
    fn project_xml_profile_handles_namespaces_attrs_arrays_mixed_and_zero_leakage() {
        let sentinel_attr = "SECRET_ATTR_PAYLOAD_9911";
        let sentinel_text = "SECRET_TEXT_PAYLOAD_8822";
        let sentinel_mixed = "SECRET_MIXED_PAYLOAD_7733";
        let xml_doc = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<cat:catalog xmlns:cat="http://example.com/catalog" xmlns:meta="http://example.com/meta" version="{sentinel_attr}">
  <cat:book id="b1" meta:lang="en">
    <cat:title>{sentinel_text}</cat:title>
    <cat:summary>{sentinel_mixed}<cat:em>highlighted</cat:em> trailing</cat:summary>
    <cat:tag>rust</cat:tag>
    <cat:tag>xml</cat:tag>
  </cat:book>
  <cat:book id="b2">
    <cat:title>Another secret value</cat:title>
    <cat:note/>
  </cat:book>
</cat:catalog>
"#
        );

        let path = temp_xml_path("full");
        std::fs::write(&path, xml_doc.as_bytes()).unwrap();
        let profile = xml_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let result = project_xml_profile(&profile);
        assert!(!result.truncated);
        assert!(!result.scan_cap_hit);
        assert!(!result.metadata_cap_hit);
        assert!(result.diagnostics.is_empty());

        // Zero payload leakage check across the entire serialized shape JSON.
        let serialized = serde_json::to_string(&result.profile).unwrap();
        assert!(!serialized.contains(sentinel_attr));
        assert!(!serialized.contains(sentinel_text));
        assert!(!serialized.contains(sentinel_mixed));
        assert!(!serialized.contains("highlighted"));
        assert!(!serialized.contains("Another secret value"));
        assert!(!serialized.contains("rust"));

        let ShapeProfile::Tree { root, truncated } = &result.profile else {
            panic!("expected Tree profile");
        };
        assert!(!truncated);

        let ShapeNode::Object {
            field_order,
            fields,
            total_instances,
            ..
        } = root
        else {
            panic!("expected root Object");
        };
        assert_eq!(*total_instances, 1);
        assert_eq!(field_order, &vec!["ns0:catalog".to_owned()]);

        let ShapeNode::Object {
            field_order: cat_order,
            fields: cat_fields,
            total_instances: cat_instances,
            ..
        } = &fields["ns0:catalog"].shape
        else {
            panic!("expected catalog Object");
        };
        assert_eq!(*cat_instances, 1);
        assert_eq!(
            cat_order,
            &vec!["@version".to_owned(), "ns0:book".to_owned()]
        );
        assert_eq!(cat_fields["@version"].presence_count, 1);
        assert!(matches!(
            cat_fields["@version"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));

        // Repeated <cat:book> elements become an Array wrapping the book Object shape.
        let ShapeNode::Array {
            element_count,
            min_length,
            max_length,
            element_shape: Some(book_shape),
            total_instances: arr_instances,
        } = &cat_fields["ns0:book"].shape
        else {
            panic!("expected ns0:book to project as Array");
        };
        assert_eq!(*element_count, 2);
        assert_eq!(*min_length, 2);
        assert_eq!(*max_length, 2);
        assert_eq!(*arr_instances, 1);

        let ShapeNode::Object {
            fields: book_fields,
            total_instances: book_instances,
            ..
        } = book_shape.as_ref()
        else {
            panic!("expected book element_shape Object");
        };
        assert_eq!(*book_instances, 2);
        assert_eq!(book_fields["@id"].presence_count, 2);
        assert_eq!(book_fields["@ns1:lang"].presence_count, 1);
        assert_eq!(book_fields["ns0:title"].presence_count, 2);
        assert!(matches!(
            book_fields["ns0:title"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));

        // Mixed <cat:summary> emits both child `ns0:em` and `#text`.
        assert_eq!(book_fields["ns0:summary"].presence_count, 1);
        let ShapeNode::Object {
            fields: summary_fields,
            ..
        } = &book_fields["ns0:summary"].shape
        else {
            panic!("expected mixed summary Object");
        };
        assert!(summary_fields.contains_key("ns0:em"));
        assert!(summary_fields.contains_key("#text"));
        assert_eq!(summary_fields["#text"].presence_count, 1);

        // Repeated <cat:tag> (2 on book 1, 0 on book 2) projects as Array with min=0, max=2.
        let ShapeNode::Array {
            element_count: tag_count,
            min_length: tag_min,
            max_length: tag_max,
            ..
        } = &book_fields["ns0:tag"].shape
        else {
            panic!("expected ns0:tag Array");
        };
        assert_eq!(*tag_count, 2);
        assert_eq!(*tag_min, 0);
        assert_eq!(*tag_max, 2);

        // Empty leaf <cat:note/> projects as empty Object with presence 1 of 2 books.
        assert_eq!(book_fields["ns0:note"].presence_count, 1);
        assert!(matches!(
            &book_fields["ns0:note"].shape,
            ShapeNode::Object { fields, .. } if fields.is_empty()
        ));
    }

    /// Verifies text-only root element with attributes emits `@attr` and `#text`.
    #[test]
    fn project_xml_profile_emits_text_field_when_leaf_also_has_attributes() {
        let path = temp_xml_path("attr_text");
        std::fs::write(&path, b"<price currency=\"EUR\">42.50</price>").unwrap();
        let profile = xml_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let result = project_xml_profile(&profile);
        let ShapeProfile::Tree { root, .. } = result.profile else {
            panic!("expected Tree");
        };
        let ShapeNode::Object { fields, .. } = root else {
            panic!("expected outer Object");
        };
        let ShapeNode::Object {
            field_order,
            fields: price_fields,
            ..
        } = &fields["price"].shape
        else {
            panic!("expected price Object");
        };
        assert_eq!(
            field_order,
            &vec!["@currency".to_owned(), "#text".to_owned()]
        );
        assert_eq!(price_fields["@currency"].presence_count, 1);
        assert_eq!(price_fields["#text"].presence_count, 1);
    }

    /// Verifies defensive handling of empty or mutated cyclic `XmlProfile` inputs without panicking.
    #[test]
    fn project_xml_profile_handles_empty_and_cyclic_profiles_without_panic() {
        let empty = XmlProfile::default();
        let empty_res = project_xml_profile(&empty);
        assert!(!empty_res.truncated);
        assert!(matches!(
            empty_res.profile,
            ShapeProfile::Tree {
                root: ShapeNode::Object { ref fields, .. },
                truncated: false
            } if fields.is_empty()
        ));

        // Mutate a real two-node profile into a parent cycle (0 -> 1 -> 0) and confirm clean cap halt.
        let path = temp_xml_path("cyclic");
        std::fs::write(&path, b"<a><b/></a>").unwrap();
        let mut cyclic = xml_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        cyclic.paths[0].parent_id = Some(1);

        let cyclic_res = project_xml_profile(&cyclic);
        assert!(cyclic_res.truncated);
        assert!(cyclic_res.metadata_cap_hit);
    }

    /// Verifies a simple text-only root element projects cleanly to root Object -> Scalar(String).
    #[test]
    fn project_xml_profile_handles_text_only_leaf_root() {
        let path = temp_xml_path("text_root");
        std::fs::write(&path, b"<greeting>CONFIDENTIAL_HELLO_1234</greeting>").unwrap();
        let profile = xml_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let result = project_xml_profile(&profile);
        let serialized = serde_json::to_string(&result.profile).unwrap();
        assert!(!serialized.contains("CONFIDENTIAL_HELLO_1234"));
        let ShapeProfile::Tree { root, truncated } = result.profile else {
            panic!("expected Tree");
        };
        assert!(!truncated);
        let ShapeNode::Object { fields, .. } = root else {
            panic!("expected Object");
        };
        assert!(matches!(
            fields["greeting"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                telemetry: LeafTelemetry {
                    count: 1,
                    null_count: 0,
                    ..
                }
            }
        ));
    }
}

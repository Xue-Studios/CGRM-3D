//! Requests that used to build something else, lose volume or never end, without a word.
//! They go in as JSON because that is what a language model sends.

use cgrm_3d::{build_scene, GeometryDiagnostics, PairInteraction, Scene3DSpec};
use std::f64::consts::PI;

fn ask(json: &str) -> Result<GeometryDiagnostics, String> {
    let spec: Scene3DSpec = serde_json::from_str(json).map_err(|e| e.to_string())?;
    build_scene(&spec, false).map(|m| m.mesh.diagnostics)
}

fn root(node: &str) -> GeometryDiagnostics {
    ask(&format!(r#"{{"material":"pla","root":{node}}}"#)).unwrap_or_else(|e| panic!("{node}\n{e}"))
}

fn rejects(node: &str, word: &str) {
    let e = ask(&format!(r#"{{"root":{node}}}"#)).map(|d| d.volume_mm3).expect_err(node);
    assert!(e.contains(word), "{node}\nerror was: {e}");
}

fn near(got: f64, want: f64, rel: f64) {
    assert!((got / want - 1.0).abs() < rel, "got {got}, expected {want}");
}

fn pair(a: &str, b: &str) -> PairInteraction {
    let d = ask(&format!(r#"{{"parts":[{{"name":"a","material":"pla","root":{a}}},{{"name":"b","material":"pla","root":{b}}}]}}"#)).unwrap();
    d.assembly.unwrap().interactions[0].clone()
}

#[test]
fn a_piece_too_thin_for_the_grid_is_not_measured() {
    rejects(r#"{"op":"box","size":[100,1,100]}"#, "resolution");
    rejects(r#"{"op":"cylinder","radius":1,"height":100}"#, "resolution");
    let hole = r#"{"op":"subtract","children":[{"op":"box","size":[200,20,200]},{"op":"cylinder","radius":1,"height":30}]}"#;
    rejects(hole, "vanish");
    // With the resolution it asks for, it is right.
    let plate = ask(r#"{"material":"pla","resolution":256,"root":{"op":"box","size":[100,1,100]}}"#).unwrap();
    near(plate.volume_mm3, 10_000.0, 0.01);
    let block = root(r#"{"op":"box","size":[40,20,10]}"#);
    assert!(!block.thin_wall_warning && block.warnings.is_empty(), "{:?}", block.warnings);
}

#[test]
fn a_thin_wall_left_by_a_cut_is_seen_too() {
    let cup = |inner: f64| format!(r#"{{"op":"subtract","children":[{{"op":"cylinder","radius":30,"height":40}},{{"op":"cylinder","radius":{inner},"height":50}}]}}"#);
    rejects(&cup(29.6), "thin");
    near(root(&cup(24.0)).volume_mm3, PI * (900.0 - 576.0) * 40.0, 0.01);
}

#[test]
fn mirror_keeps_the_piece_on_either_side() {
    let one = 4.0 / 3.0 * PI * 512.0;
    for x in [-20, 20] {
        let d = root(&format!(r#"{{"op":"mirror","axis":"x","children":[{{"op":"sphere","radius":8,"translate":[{x},0,0]}}]}}"#));
        near(d.volume_mm3, 2.0 * one, 0.015);
        assert_eq!(d.connected_components, 2);
    }
}

#[test]
fn every_copy_of_a_polar_array_is_whole() {
    for n in [8, 33, 64] {
        let array = format!(r#"{{"op":"polar_array","count":{n},"array_radius":60,"children":[{{"op":"cylinder","radius":2.4,"height":6,"translate":[0,0,9]}}]}}"#);
        let d = ask(&format!(r#"{{"material":"pla","resolution":200,"root":{array}}}"#)).unwrap();
        near(d.volume_mm3, n as f64 * PI * 2.4 * 2.4 * 6.0, 0.05);
        assert_eq!(d.connected_components, n);
    }
}

#[test]
fn a_size_that_is_missing_or_misspelt_is_an_error() {
    rejects(r#"{"op":"box"}"#, "needs size");
    rejects(r#"{"op":"sphere"}"#, "needs radius");
    rejects(r#"{"op":"sphere","diameter":50}"#, "diameter");
    rejects(r#"{"op":"cylinder","radius":5}"#, "needs height");
    rejects(r#"{"op":"sphere","radius":5,"height":9}"#, "does not use height");
    rejects(r#"{"op":"linear_array","count":3,"children":[{"op":"sphere","radius":5}]}"#, "needs step");
    rejects(r#"{"op":"polar_array","children":[{"op":"sphere","radius":5}]}"#, "needs count");
    rejects(r#"{"op":"pyramid"}"#, "Use one of");
}

#[test]
fn a_value_out_of_range_is_an_error_and_not_another_value() {
    rejects(r#"{"op":"box","size":[10,-10,10]}"#, "over 0");
    rejects(r#"{"op":"box","size":[10,1e12,10]}"#, "up to");
    rejects(r#"{"op":"sphere","radius":5,"translate":[1e300,0,0]}"#, "translate");
    rejects(r#"{"op":"sphere","radius":5,"scale":0}"#, "scale");
    rejects(r#"{"op":"sphere","radius":5,"scale":200}"#, "scale");
    rejects(r#"{"op":"box","size":[10,10,10],"round":9}"#, "round");
    rejects(r#"{"op":"mirror","axis":"up","children":[{"op":"sphere","radius":5}]}"#, "axis");
    rejects(r#"{"op":"linear_array","count":100,"step":[20,0,0],"children":[{"op":"sphere","radius":5}]}"#, "count");
    for color in ["red", "ñaaña", "éé12", "+1+2+3"] {
        rejects(&format!(r#"{{"op":"sphere","radius":5,"color":"{color}"}}"#), "RRGGBB");
    }
    assert!(ask(r#"{"resolution":5000,"root":{"op":"sphere","radius":5}}"#).unwrap_err().contains("resolution"));
    // One copy is one piece, not two.
    near(root(r#"{"op":"linear_array","count":1,"step":[20,0,0],"children":[{"op":"box","size":[10,10,10]}]}"#).volume_mm3, 1000.0, 0.01);
}

#[test]
fn an_unknown_material_does_not_weigh_as_pla() {
    let with = |extra: &str| ask(&format!(r#"{{{extra}"root":{{"op":"box","size":[10,10,10]}}}}"#));
    assert!(with(r#""material":"unobtainium","#).unwrap_err().contains("aluminum_6061"));
    near(with(r#""material":"unobtainium","density_g_cm3":5,"#).unwrap().estimated_mass_g, 5.0, 0.01);
    near(with(r#""material":"Aluminum 6061","#).unwrap().estimated_mass_g, 2.7, 0.01);
    assert!(with(r#""material":"pla","density_g_cm3":5,"#).unwrap_err().contains("only one"));
    assert!(with("").unwrap().warnings.iter().any(|w| w.contains("material")));
}

#[test]
fn contact_follows_the_measured_gap() {
    let ball = |x: f64| format!(r#"{{"op":"sphere","radius":10,"translate":[{x},0,0]}}"#);
    for (x, status, gap) in [(23.0, "CLEARANCE", 3.0), (20.1, "CLEARANCE", 0.1), (20.0, "TOUCHING", 0.0), (19.97, "COLLISION", -0.03), (19.0, "COLLISION", -1.0)] {
        let p = pair(&ball(0.0), &ball(x));
        assert_eq!(p.status, status, "{x}");
        assert!((p.min_signed_gap_mm - gap).abs() < 0.005, "{x}: {}", p.min_signed_gap_mm);
    }
    // An M3 bolt in a 3.2 mm hole has 0.1 mm around it.
    let plate = r#"{"op":"subtract","children":[{"op":"box","size":[12,4,12]},{"op":"cylinder","radius":1.6,"height":6}]}"#;
    let p = pair(plate, r#"{"op":"cylinder","radius":1.5,"height":10}"#);
    assert_eq!(p.status, "CLEARANCE");
    assert!((p.clearance_mm - 0.1).abs() < 0.005, "{}", p.clearance_mm);
    // Corner to corner, where no triangle of the mesh reaches the corner.
    let cube = |t: f64| format!(r#"{{"op":"box","size":[10,10,10],"translate":[{t},{t},{t}]}}"#);
    let p = pair(&cube(0.0), &cube(11.0));
    assert!((p.clearance_mm - 3f64.sqrt()).abs() < 0.01, "{}", p.clearance_mm);
}

fn stable(parts: &str) -> bool {
    ask(&format!(r#"{{"parts":[{parts}]}}"#)).unwrap().assembly.unwrap().tipping_stable
}

#[test]
fn stability_looks_at_the_outline_of_what_rests() {
    let part = |name: &str, material: &str, node: &str| format!(r#"{{"name":"{name}","material":"{material}","root":{node}}}"#);
    // A foot in the shape of an L, and the weight over the corner that it does not have.
    let foot = r#"{"op":"union","children":[{"op":"box","size":[60,6,12],"translate":[0,3,-24]},{"op":"box","size":[12,6,60],"translate":[-24,3,0]}]}"#;
    let weight = |x: f64, z: f64| format!(r#"{{"op":"box","size":[20,20,20],"translate":[{x},16,{z}]}}"#);
    assert!(!stable(&[part("foot", "pla", foot), part("weight", "steel", &weight(20.0, 20.0))].join(",")));
    assert!(stable(&[part("foot", "pla", foot), part("weight", "steel", &weight(-15.0, -15.0))].join(",")));
    // A ball rests on one point; a table, on the outline of its four legs.
    assert!(!stable(&part("ball", "steel", r#"{"op":"sphere","radius":10}"#)));
    let table = r#"{"op":"union","children":[{"op":"box","size":[80,6,80],"translate":[0,40,0]},{"op":"polar_array","count":4,"array_radius":45,"children":[{"op":"cylinder","radius":4,"height":40,"translate":[0,20,0]}]}]}"#;
    assert!(stable(&part("table", "oak_wood", table)));
}

#[test]
fn an_assembly_turns_with_the_weight_of_each_part() {
    // Steel and plastic, 30 mm apart: the average density around the middle is wrong.
    let d = ask(r#"{"parts":[{"name":"s","material":"steel_304","root":{"op":"box","size":[10,10,10]}},
        {"name":"p","material":"pla","root":{"op":"box","size":[10,10,10],"translate":[30,0,0]}}]}"#).unwrap();
    let (ms, mp) = (7.93e-3, 1.24e-3);
    let own = (ms + mp) * (2.0 * 0.01f64.powi(2)) / 12.0;
    let apart = ms * mp / (ms + mp) * 0.03f64.powi(2);
    near(d.inertia_diagonal_kg_m2[0], own, 0.02);
    near(d.inertia_diagonal_kg_m2[1], own + apart, 0.02);
    near(d.estimated_mass_g, 9.17, 0.01);
}

#[test]
fn a_part_without_material_takes_the_one_of_the_scene() {
    let d = ask(r#"{"material":"copper","parts":[{"name":"a","root":{"op":"box","size":[10,10,10]}}]}"#).unwrap();
    near(d.estimated_mass_g, 8.96, 0.01);
    assert!(ask(r#"{"root":{"op":"sphere","radius":5},"parts":[{"name":"a","root":{"op":"sphere","radius":5}}]}"#).unwrap_err().contains("not both"));
}

#[test]
fn small_parts_keep_their_figures() {
    let d = root(r#"{"op":"sphere","radius":1.5}"#);
    let (m, r) = (d.estimated_mass_g / 1000.0, 1.5e-3);
    near(d.inertia_diagonal_kg_m2[0], 0.4 * m * r * r, 0.02);
}

#[test]
fn too_many_copies_end_in_an_error_and_not_in_a_wait() {
    let mut node = r#"{"op":"box","size":[900,900,900]}"#.to_string();
    for _ in 0..4 {
        node = format!(r#"{{"op":"linear_array","count":64,"step":[1,0,0],"children":[{node}]}}"#);
    }
    rejects(&node, "too heavy");
}

/// Second round. The numbers came from the mesh, which cuts edges and tips short.
#[test]
fn volume_and_size_are_those_of_the_shape() {
    let cases = [
        (r#"{"op":"box","size":[30,16,84]}"#, 40_320.0, [30.0, 16.0, 84.0]),
        (r#"{"op":"box","size":[100,2,100]}"#, 20_000.0, [100.0, 2.0, 100.0]),
        (r#"{"op":"cone","radius_bottom":10,"radius_top":0,"height":65}"#, PI * 6500.0 / 3.0, [20.0, 65.0, 20.0]),
        (r#"{"op":"cone","radius_bottom":5,"height":100}"#, PI * 2500.0 / 3.0, [10.0, 100.0, 10.0]),
        (r#"{"op":"torus","major_radius":30,"minor_radius":6}"#, 2.0 * PI * PI * 30.0 * 36.0, [72.0, 12.0, 72.0]),
        (r#"{"op":"box","size":[40,10,25],"rotate_deg":[33,21,57]}"#, 10_000.0, [41.82, 38.64, 38.99]),
        (r#"{"op":"subtract","children":[{"op":"cylinder","radius":20,"height":50},{"op":"cylinder","radius":17,"height":60}]}"#, PI * 111.0 * 50.0, [40.0, 50.0, 40.0]),
        (r#"{"op":"union","children":[{"op":"box","size":[60,6,6]},{"op":"box","size":[6,60,6]}]}"#, 4104.0, [60.0, 60.0, 6.0]),
        (r#"{"op":"polar_array","count":7,"array_radius":30,"children":[{"op":"sphere","radius":5}]}"#, 7.0 * 4.0 / 3.0 * PI * 125.0, [67.05, 10.0, 68.5]),
    ];
    for (node, volume, dims) in cases {
        let d = root(node);
        let off = 100.0 * (d.volume_mm3 / volume - 1.0).abs();
        assert!(off < 0.02 && off <= d.volume_uncertainty_pct, "{node}: {} mm3, expected {volume}, margin {}%", d.volume_mm3, d.volume_uncertainty_pct);
        for i in [1, 0, 2] {
            let slack = if node.contains("polar") && i != 1 { 0.5 } else { 0.011 };
            assert!((d.dimensions_mm[i] - dims[i]).abs() < slack, "{node}: {:?}, expected {dims:?}", d.dimensions_mm);
        }
    }
    // The files do lose the tip, and that is said.
    let cone = root(cases[2].0);
    assert!(cone.warnings.iter().any(|w| w.contains("tip")), "{:?}", cone.warnings);
}

#[test]
fn many_copies_are_measured_near_and_not_all_at_once() {
    let holes = r#"{"op":"subtract","children":[{"op":"box","size":[100,8,100]},{"op":"linear_array","count":8,"step":[12,0,0],"children":[{"op":"linear_array","count":8,"step":[0,0,12],"children":[{"op":"cylinder","radius":4,"height":20}]}]}]}"#;
    let d = root(holes);
    let want = 80_000.0 - 64.0 * PI * 16.0 * 8.0;
    assert!((d.volume_mm3 / want - 1.0).abs() < 1e-3, "{} against {want}", d.volume_mm3);
}

#[test]
fn a_cutter_that_cuts_nothing_is_said() {
    let plate = |hole: &str| format!(r#"{{"op":"subtract","children":[{{"op":"box","size":[60,5,40]}},{{"op":"cylinder","radius":4,"height":20{hole}}}]}}"#);
    let said = |d: &GeometryDiagnostics| d.warnings.iter().any(|w| w.contains("removes nothing"));
    assert!(!said(&root(&plate(""))));
    let missed = root(&plate(r#","translate":[0,0,40]"#));
    assert!(said(&missed), "{:?}", missed.warnings);
    let inside = format!(r#"{{"op":"linear_array","count":2,"step":[80,0,0],"children":[{}]}}"#, plate(r#","translate":[0,30,0]"#));
    assert!(said(&root(&inside)));
}

#[test]
fn a_measure_given_twice_or_not_used_is_an_error() {
    rejects(r#"{"op":"cylinder","radius":5,"height":20,"centered":false}"#, "centred");
    rejects(r#"{"op":"cone","radius":9,"radius_bottom":5,"height":10}"#, "both");
    rejects(r#"{"op":"torus","radius":9,"major_radius":20,"minor_radius":4}"#, "both");
    rejects(r#"{"op":"polar_array","count":6,"radius":3,"array_radius":20,"children":[{"op":"sphere","radius":3}]}"#, "both");
    let twins = r#"{"material":"pla","parts":[{"name":"leg","root":{"op":"sphere","radius":5}},{"name":"leg","root":{"op":"sphere","radius":5,"translate":[20,0,0]}}]}"#;
    assert!(ask(twins).map(|d| d.volume_mm3).unwrap_err().contains("leg"));
    // 1.24 was also the value that meant "not given".
    let cube = |extra: &str| ask(&format!(r#"{{{extra}"root":{{"op":"box","size":[10,10,10]}}}}"#));
    assert!(cube(r#""material":"aluminum","density_g_cm3":1.24,"#).is_err());
    assert!(cube(r#""density_g_cm3":1.24,"#).unwrap().warnings.is_empty());
    assert_eq!(cube("").unwrap().warnings.len(), 1);
}

#[test]
fn shared_space_is_measured_like_a_solid() {
    let ball = |x: i32| format!(r#"{{"op":"sphere","radius":10,"translate":[{x},0,0]}}"#);
    near(pair(&ball(0), &ball(15)).interference_mm3, PI / 12.0 * 25.0 * 55.0, 1e-3);
    let block = |x: i32| format!(r#"{{"op":"box","size":[20,20,20],"translate":[{x},0,0]}}"#);
    near(pair(&block(0), &block(15)).interference_mm3, 2000.0, 1e-3);
}

#[test]
fn one_part_also_hands_over_si_quantities() {
    let d = root(r#"{"op":"box","size":[100,100,100],"translate":[50,0,0]}"#);
    let si = |name: &str| (d.sci_handoff[name].value, d.sci_handoff[name].unit.as_str());
    near(si("mass").0, 1.24, 1e-4);
    near(si("volume").0, 1e-3, 1e-4);
    near(si("center_of_mass_x").0, 0.05, 1e-4);
    near(si("inertia_xx").0, 1.24 * 0.02 / 12.0, 1e-3);
    assert_eq!((si("mass").1, si("volume").1, si("inertia_xx").1), ("kg", "m^3", "kg*m^2"));
}

#[test]
fn the_resolution_that_an_error_asks_for_is_enough() {
    let asked = |node: &str, from: usize| {
        let spec = |res: usize| format!(r#"{{"material":"aluminum_6061","resolution":{res},"root":{node}}}"#);
        let error = ask(&spec(from)).map(|d| d.volume_mm3).expect_err(node);
        let number = error.split("Use resolution ").nth(1).unwrap_or_else(|| panic!("{error}"));
        let res: usize = number.chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap();
        ask(&spec(res)).unwrap_or_else(|e| panic!("{node} at {res}: {e}"));
    };
    // The cut leaves walls thinner than any of the pieces
    asked(r#"{"op":"subtract","children":[{"op":"cylinder","radius":37,"height":7.2},{"op":"cylinder","radius":34.1,"height":8.2}]}"#, 40);
    asked(r#"{"op":"subtract","children":[{"op":"cylinder","radius":38,"height":5.3},{"op":"cylinder","radius":36.1,"height":6.3}]}"#, 24);
    asked(r#"{"op":"subtract","children":[{"op":"box","size":[180,8,111]},{"op":"box","size":[174.8,9,105.8]}]}"#, 24);
    // A plain frame needs no higher resolution than the usual one
    root(r#"{"op":"subtract","children":[{"op":"box","size":[100,5,80]},{"op":"box","size":[80,5,60]}]}"#);
}

const WIDE: usize = 1600;

/// The four views of a piece, as red, green and blue.
fn picture(node: &str) -> Vec<[u8; 3]> {
    let spec: Scene3DSpec = serde_json::from_str(&format!(r#"{{"material":"pla","root":{node}}}"#)).unwrap();
    let bytes = build_scene(&spec, true).unwrap_or_else(|e| panic!("{node}\n{e}")).studio_png.expect("a picture");
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().unwrap();
    let mut rgb = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut rgb).unwrap();
    rgb.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()
}

/// The same solid cut in two ways has the same picture, whatever is left of the cutter outside of it.
fn same_picture(flush: &str, longer: &str) -> Vec<[u8; 3]> {
    let (a, b) = (picture(flush), picture(longer));
    // The header has the hash of each one.
    let views = || a.iter().zip(&b).skip(WIDE * 90);
    let other = views().filter(|(p, q)| p.iter().zip(*q).any(|(x, y)| x.abs_diff(*y) > 20)).count();
    assert!(other * 250 < views().count(), "{other} pixels of {} are not the same\n{flush}", views().count());
    a
}

#[test]
fn a_cut_as_long_as_its_piece_leaves_an_open_hole() {
    // The middle of the view from above, and a corner of it where there is nothing
    let (middle, nothing) = (WIDE * 484 + 1335, WIDE * 600 + 1100);
    let less = |piece: &str, cut: &str| format!(r#"{{"op":"subtract","children":[{piece},{cut}]}}"#);
    let plate = r#"{"op":"box","size":[60,20,40]}"#;

    let wheel = r#"{"op":"cylinder","radius":316,"height":205}"#;
    let ring = same_picture(&less(wheel, r#"{"op":"cylinder","radius":203,"height":205}"#), &less(wheel, r#"{"op":"cylinder","radius":203,"height":260}"#));
    assert_eq!(ring[middle], ring[nothing], "the hole of a cylinder");

    let frame = same_picture(&less(plate, r#"{"op":"box","size":[20,20,20]}"#), &less(plate, r#"{"op":"box","size":[20,30,20]}"#));
    assert_eq!(frame[middle], frame[nothing], "the hole of a box");

    // It ends at the face above, and goes out through the one below.
    let one = same_picture(&less(plate, r#"{"op":"cylinder","radius":9,"height":25,"translate":[0,-2.5,0]}"#), &less(plate, r#"{"op":"cylinder","radius":9,"height":30}"#));
    assert_eq!(one[middle], one[nothing], "a hole that ends at one face");

    // From the face above to the middle of the piece: there is a bottom to see.
    let blind = same_picture(&less(plate, r#"{"op":"box","size":[20,10,20],"translate":[0,5,0]}"#), &less(plate, r#"{"op":"box","size":[20,14,20],"translate":[0,7,0]}"#));
    assert_ne!(blind[middle], blind[nothing], "the bottom of a hole that doesn't go through");
}

//! Deterministic Engineering Material Properties Table for CGRM-3D + CGRM-Sci coupling.
//!
//! Provides canonical room-temperature physical properties (density, Young's modulus,
//! yield strength, thermal conductivity, melting point) for multi-material assemblies.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialProps {
    pub name: String,
    pub density_g_cm3: f64,
    pub youngs_modulus_gpa: f64,
    pub yield_strength_mpa: f64,
    pub thermal_k_w_mk: f64,
    pub melting_point_k: f64,
    pub default_color: String,
}

pub fn lookup_material(name: Option<&str>, fallback_density: f64) -> MaterialProps {
    let key = name.unwrap_or("").trim().to_ascii_lowercase();
    match key.as_str() {
        "pla" => MaterialProps {
            name: "pla".into(),
            density_g_cm3: 1.24,
            youngs_modulus_gpa: 3.5,
            yield_strength_mpa: 60.0,
            thermal_k_w_mk: 0.13,
            melting_point_k: 448.0,
            default_color: "#38BDF8".into(),
        },
        "petg" => MaterialProps {
            name: "petg".into(),
            density_g_cm3: 1.27,
            youngs_modulus_gpa: 2.1,
            yield_strength_mpa: 50.0,
            thermal_k_w_mk: 0.19,
            melting_point_k: 503.0,
            default_color: "#22D3EE".into(),
        },
        "abs" => MaterialProps {
            name: "abs".into(),
            density_g_cm3: 1.04,
            youngs_modulus_gpa: 2.3,
            yield_strength_mpa: 43.0,
            thermal_k_w_mk: 0.17,
            melting_point_k: 483.0,
            default_color: "#F59E0B".into(),
        },
        "aluminum" | "aluminium" | "al" | "aluminum_6061" | "al6061" => MaterialProps {
            name: "aluminum_6061".into(),
            density_g_cm3: 2.70,
            youngs_modulus_gpa: 68.9,
            yield_strength_mpa: 276.0,
            thermal_k_w_mk: 167.0,
            melting_point_k: 925.0,
            default_color: "#94A3B8".into(),
        },
        "steel" | "steel_304" | "stainless" | "stainless_steel" => MaterialProps {
            name: "steel_304".into(),
            density_g_cm3: 7.93,
            youngs_modulus_gpa: 193.0,
            yield_strength_mpa: 215.0,
            thermal_k_w_mk: 16.2,
            melting_point_k: 1698.0,
            default_color: "#64748B".into(),
        },
        "titanium" | "ti" | "titanium_ti64" | "ti64" => MaterialProps {
            name: "titanium_ti64".into(),
            density_g_cm3: 4.43,
            youngs_modulus_gpa: 113.8,
            yield_strength_mpa: 880.0,
            thermal_k_w_mk: 6.7,
            melting_point_k: 1933.0,
            default_color: "#CBD5E1".into(),
        },
        "copper" | "cu" => MaterialProps {
            name: "copper".into(),
            density_g_cm3: 8.96,
            youngs_modulus_gpa: 117.0,
            yield_strength_mpa: 70.0,
            thermal_k_w_mk: 401.0,
            melting_point_k: 1358.0,
            default_color: "#EA580C".into(),
        },
        "brass" => MaterialProps {
            name: "brass".into(),
            density_g_cm3: 8.50,
            youngs_modulus_gpa: 100.0,
            yield_strength_mpa: 200.0,
            thermal_k_w_mk: 109.0,
            melting_point_k: 1200.0,
            default_color: "#EAB308".into(),
        },
        "carbon_fiber" | "cf" | "cfrp" => MaterialProps {
            name: "carbon_fiber".into(),
            density_g_cm3: 1.55,
            youngs_modulus_gpa: 150.0,
            yield_strength_mpa: 1200.0,
            thermal_k_w_mk: 7.0,
            melting_point_k: 620.0,
            default_color: "#334155".into(),
        },
        "oak_wood" | "wood" => MaterialProps {
            name: "oak_wood".into(),
            density_g_cm3: 0.75,
            youngs_modulus_gpa: 11.0,
            yield_strength_mpa: 45.0,
            thermal_k_w_mk: 0.17,
            melting_point_k: 573.0,
            default_color: "#A16207".into(),
        },
        "glass" | "borosilicate" => MaterialProps {
            name: "glass".into(),
            density_g_cm3: 2.23,
            youngs_modulus_gpa: 64.0,
            yield_strength_mpa: 33.0,
            thermal_k_w_mk: 1.14,
            melting_point_k: 1093.0,
            default_color: "#BAE6FD".into(),
        },
        "water" | "h2o" => MaterialProps {
            name: "water".into(),
            density_g_cm3: 1.00,
            youngs_modulus_gpa: 0.0,
            yield_strength_mpa: 0.0,
            thermal_k_w_mk: 0.60,
            melting_point_k: 273.15,
            default_color: "#0EA5E9".into(),
        },
        "silicon" | "si" => MaterialProps {
            name: "silicon".into(),
            density_g_cm3: 2.33,
            youngs_modulus_gpa: 130.0,
            yield_strength_mpa: 165.0,
            thermal_k_w_mk: 149.0,
            melting_point_k: 1687.0,
            default_color: "#475569".into(),
        },
        _ => MaterialProps {
            name: if key.is_empty() { "custom".into() } else { key },
            density_g_cm3: fallback_density.clamp(0.1, 25.0),
            youngs_modulus_gpa: 0.0,
            yield_strength_mpa: 0.0,
            thermal_k_w_mk: 0.0,
            melting_point_k: 0.0,
            default_color: "#38BDF8".into(),
        },
    }
}

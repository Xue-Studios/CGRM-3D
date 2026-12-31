//! CGRM-3D CLI — Deterministic parametric 3D CSG/SDF CAD, STL/OBJ mesher & studio renderer.

use std::fs;
use std::io::Read;
use std::path::PathBuf;

use cgrm_3d::{build_scene, list_presets, preset_spec, Scene3DSpec, LLM_3D_SYSTEM_PROMPT};

fn usage() {
    eprintln!(
        "cgrm-3d v0.2.0 — Deterministic float64 3D CAD, Multi-Material Assembly & Studio Renderer\n\
         \n\
         USAGE:\n\
           cgrm-3d preset <name> [--stl out.stl] [--glb out.glb] [--obj out.obj] [--png out.png] [--json-out spec.json]\n\
           cgrm-3d build (--in spec.json | --stdin) [--stl out.stl] [--glb out.glb] [--obj out.obj] [--png out.png]\n\
           cgrm-3d list-presets\n\
           cgrm-3d spec\n"
    );
}

fn write_with_dirs(path: &PathBuf, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

struct OutputFlags {
    stl: Option<PathBuf>,
    glb: Option<PathBuf>,
    obj: Option<PathBuf>,
    png: Option<PathBuf>,
    json_out: Option<PathBuf>,
    in_path: Option<PathBuf>,
    use_stdin: bool,
}

fn parse_flags(slice: &[String]) -> OutputFlags {
    let mut f = OutputFlags {
        stl: None,
        glb: None,
        obj: None,
        png: None,
        json_out: None,
        in_path: None,
        use_stdin: false,
    };
    let mut i = 0usize;
    while i < slice.len() {
        match slice[i].as_str() {
            "--stl" if i + 1 < slice.len() => { f.stl = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--glb" if i + 1 < slice.len() => { f.glb = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--obj" if i + 1 < slice.len() => { f.obj = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--png" if i + 1 < slice.len() => { f.png = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--json-out" if i + 1 < slice.len() => { f.json_out = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--in" if i + 1 < slice.len() => { f.in_path = Some(PathBuf::from(&slice[i + 1])); i += 2; }
            "--stdin" => { f.use_stdin = true; i += 1; }
            other => {
                eprintln!("Unknown flag: {other}");
                std::process::exit(1);
            }
        }
    }
    f
}

fn execute_and_save(spec: &Scene3DSpec, flags: &OutputFlags) {
    let built = match build_scene(spec, flags.png.is_some()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Build error: {e}");
            std::process::exit(1);
        }
    };

    if let Some(ref p) = flags.stl {
        if let Err(e) = write_with_dirs(p, &built.mesh.stl_bytes) {
            eprintln!("Failed writing STL '{}': {e}", p.display());
            std::process::exit(1);
        }
    }
    if let Some(ref p) = flags.glb {
        if let Err(e) = write_with_dirs(p, &built.mesh.glb_bytes) {
            eprintln!("Failed writing GLB '{}': {e}", p.display());
            std::process::exit(1);
        }
    }
    if let Some(ref p) = flags.obj {
        if let Err(e) = write_with_dirs(p, built.mesh.obj_text.as_bytes()) {
            eprintln!("Failed writing OBJ '{}': {e}", p.display());
            std::process::exit(1);
        }
    }
    if let (Some(ref p), Some(ref bytes)) = (&flags.png, &built.studio_png) {
        if let Err(e) = write_with_dirs(p, bytes) {
            eprintln!("Failed writing PNG '{}': {e}", p.display());
            std::process::exit(1);
        }
    }

    println!("{}", serde_json::to_string_pretty(&built.mesh.diagnostics).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return;
    }

    match args[0].as_str() {
        "list-presets" => {
            for p in list_presets() {
                println!("{p}");
            }
        }
        "spec" => {
            println!("{LLM_3D_SYSTEM_PROMPT}");
        }
        "preset" => {
            if args.len() < 2 {
                eprintln!("Missing preset name.");
                std::process::exit(1);
            }
            let name = &args[1];
            let flags = parse_flags(&args[2..]);
            let spec = match preset_spec(name) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            };
            if let Some(ref jp) = flags.json_out {
                let pretty = serde_json::to_string_pretty(&spec).unwrap();
                if let Err(e) = write_with_dirs(jp, pretty.as_bytes()) {
                    eprintln!("Failed writing spec JSON: {e}");
                    std::process::exit(1);
                }
            }
            execute_and_save(&spec, &flags);
        }
        "build" => {
            let flags = parse_flags(&args[1..]);
            let raw_json = if flags.use_stdin {
                let mut buf = String::new();
                if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
                    eprintln!("Failed reading stdin: {e}");
                    std::process::exit(1);
                }
                buf
            } else if let Some(ref p) = flags.in_path {
                match fs::read_to_string(p) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Failed reading '{}': {e}", p.display());
                        std::process::exit(1);
                    }
                }
            } else {
                eprintln!("Provide either --in <spec.json> or --stdin.");
                std::process::exit(1);
            };
            let spec: Scene3DSpec = match serde_json::from_str(&raw_json) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Invalid Scene3DSpec JSON: {e}");
                    std::process::exit(1);
                }
            };
            execute_and_save(&spec, &flags);
        }
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            usage();
            std::process::exit(1);
        }
    }
}

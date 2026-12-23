// Compiles the C++ tracker core into a static library that the Rust host links
// against.
//
// Default path (no flag): the dependency-free synthetic backend, so a plain
// `c++` is enough.
//
// Real backend: set VT_BACKEND_MEDIAPIPE=1 in the environment and this script
// compiles `backend_mediapipe.cpp` (OpenCV camera capture + MediaPipe
// HolisticLandmarker) instead of `backend_synthetic.cpp`, defining the
// VT_BACKEND_MEDIAPIPE macro and wiring the extra includes/libraries:
//
//   VT_MEDIAPIPE_INCLUDE  colon-separated MediaPipe + Abseil include roots
//   VT_MEDIAPIPE_LIB_DIR  colon-separated directories containing the MediaPipe libs
//   VT_MEDIAPIPE_LIBS     space-separated library names (default: mediapipe)
//   VT_OPENCV_CFLAGS      OpenCV compiler flags (default: pkg-config --cflags opencv4)
//   VT_OPENCV_LIBS        OpenCV linker flags (default: pkg-config --libs opencv4)
//
// At runtime the holistic model bundle is read from VT_HOLISTIC_MODEL
// (default: models/holistic_landmarker.task).
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_paths(name: &str) -> Vec<PathBuf> {
    env::var(name)
        .map(|value| {
            env::split_paths(&value)
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn pkg_config(args: &[&str]) -> String {
    match Command::new("pkg-config").args(args).output() {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout).into_owned(),
        _ => String::new(),
    }
}

fn main() {
    let cpp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cpp");
    let src = cpp.join("src");
    let include = cpp.join("include");

    println!("cargo:rerun-if-env-changed=VT_BACKEND_MEDIAPIPE");
    let mediapipe = env::var("VT_BACKEND_MEDIAPIPE")
        .map(|value| !value.is_empty() && value != "0")
        .unwrap_or(false);
    println!("cargo:rustc-check-cfg=cfg(vt_mediapipe)");
    if mediapipe {
        println!("cargo:rustc-cfg=vt_mediapipe");
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(&include)
        .include(&src)
        // The core is held to -Wall -Wextra -Werror in its own build; cc adds its
        // own flags too, so only surface errors, not warnings, from here.
        .warnings(false)
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .flag_if_supported("-fno-omit-frame-pointer");

    let sources: &[&str] = if mediapipe {
        build.define("VT_BACKEND_MEDIAPIPE", None);

        for var in [
            "VT_MEDIAPIPE_INCLUDE",
            "VT_MEDIAPIPE_LIB_DIR",
            "VT_MEDIAPIPE_LIBS",
            "VT_OPENCV_CFLAGS",
            "VT_OPENCV_LIBS",
        ] {
            println!("cargo:rerun-if-env-changed={var}");
        }

        for dir in env_paths("VT_MEDIAPIPE_INCLUDE") {
            build.include(dir);
        }

        let opencv_cflags =
            env::var("VT_OPENCV_CFLAGS").unwrap_or_else(|_| pkg_config(&["--cflags", "opencv4"]));
        for token in opencv_cflags.split_whitespace() {
            build.flag(token);
        }

        let opencv_libs =
            env::var("VT_OPENCV_LIBS").unwrap_or_else(|_| pkg_config(&["--libs", "opencv4"]));
        let mut libs: Vec<String> = Vec::new();
        for token in opencv_libs.split_whitespace() {
            if let Some(name) = token.strip_prefix("-l") {
                libs.push(name.to_string());
            } else if let Some(dir) = token.strip_prefix("-L") {
                println!("cargo:rustc-link-search=native={dir}");
            }
        }
        libs.extend(
            env::var("VT_MEDIAPIPE_LIBS")
                .unwrap_or_else(|_| "mediapipe".to_string())
                .split_whitespace()
                .map(str::to_owned),
        );
        for dir in env_paths("VT_MEDIAPIPE_LIB_DIR") {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        for lib in &libs {
            println!("cargo:rustc-link-lib={lib}");
        }

        &["tracker.cpp", "backend_mediapipe.cpp"]
    } else {
        &["tracker.cpp", "backend_synthetic.cpp"]
    };

    for file in sources {
        let path = src.join(file);
        build.file(&path);
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-changed={}", include.join("vt_tracker.h").display());

    build.compile("vttracker");

    // Keep the absolute paths visible in build logs for debugging.
    let _ = PathBuf::from(&src);
}

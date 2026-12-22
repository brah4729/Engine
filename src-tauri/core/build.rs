// Compiles the C++ tracker core into a static library that the Rust host links
// against. The C++ side is dependency free on the default (synthetic) path, so a
// plain `c++` is enough; setting VT_BACKEND_MEDIAPIPE would require OpenCV and
// MediaPipe to be present and is deliberately not enabled here.
use std::path::{Path, PathBuf};

fn main() {
    let cpp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../cpp");
    let src = cpp.join("src");
    let include = cpp.join("include");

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

    for file in ["tracker.cpp", "backend_synthetic.cpp"] {
        let path = src.join(file);
        build.file(&path);
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-changed={}", include.join("vt_tracker.h").display());

    build.compile("vttracker");

    // Keep the absolute paths visible in build logs for debugging.
    let _ = PathBuf::from(&src);
}

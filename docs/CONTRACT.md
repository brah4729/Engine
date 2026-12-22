# VTuber Engine — frozen contract v1

Repo root: `/home/e/projects/py/vtuber-engine` (git repo, nothing committed yet; do NOT commit or push).

The app is a desktop VTuber motion-capture tool:

- `src-tauri/cpp/` — C++17 tracker core. C ABI in `src-tauri/cpp/include/vt_tracker.h`
  (`VT_ABI_VERSION 1`, flat POD `vt_frame` / `vt_landmark`, memcpy-able across FFI).
  Implemented: `src/tracker.cpp` (lifecycle + capture thread) and `src/backend_synthetic.cpp`
  (dependency-free procedural tracker producing MediaPipe topology: 33 pose, 21+21 hand,
  478 face landmarks, 52 blendshapes). Internal header `src/backend.h` has `BlendshapeIndex`
  (MediaPipe canonical 52 order), `PoseIndex` (BlazePose 33), `HandIndex`, `Projector`.
- `src-tauri/` (to build) — Rust host: Tauri v2 app, FFI to `vt_*`, 1€ smoothing,
  landmark→VRM retarget solver, streams frames to the webview.
- `src/`, `index.html`, `vite.config.ts`, `tsconfig.json` (to build) — Vue 3 + three.js +
  `@pixiv/three-vrm` renderer (sample avatar at `public/models/sample.vrm`, VRM 1.0, T-pose,
  arms along ±X).

## Coordinate conventions

Avatar space: Y up, +Z toward the viewer, +X = the character's left, metres, origin on the floor.

MediaPipe normalized landmarks: x → image right, y → image down, z → depth (negative = toward camera).
The synthetic backend projects avatar space with a pinhole focal model (`backend.h::Projector`):

    lm.x = 0.5 + p.x * F / aspect
    lm.y = 0.56 - (p.y - 0.95) * F
    lm.z = -p.z * F / aspect          F = 0.46, aspect = image_width / image_height

Inverse used by the Rust solver (avatar-space metres):

    p.x = (lm.x - 0.5) * aspect / F
    p.y = 0.95 - (lm.y - 0.56) / F
    p.z = -lm.z * aspect / F

(with aspect fallback 16/9 if image_width/height are zero). The solver must keep these
constants in one place with a comment: for a real camera `F` is approximate.

MediaPipe handedness: `left_*` = the person's left side, which is +X in avatar space
and appears at larger image x when the person faces the camera.

## Tauri commands (Rust `#[tauri::command]`, camelCase JSON; frontend uses `invoke`)

1. `vt_status() -> VtStatus`

        VtStatus {
          abiVersion: number, abiOk: boolean, backend: string, running: boolean,
          cameras: Array<{ index: number, name: string, backend: string }>,
          lastError: string
        }

2. `vt_start(cameraIndex?: number, width?: number, height?: number, fps?: number) -> VtStatus`
   Defaults 0 / 1280 / 720 / 60. Calls `vt_start`; on non-zero return reject with the
   `vt_last_error()` string (`Err(String)` → JS promise rejection).

3. `vt_stop() -> VtStatus`

4. `vt_set_rig(rig: RigPayload) -> void`

        RigPayload {
          hipsHeight: number,                          // normalized 'hips' rest local y
          bones: Record<string, [number, number, number]>  // rest LOCAL positions of normalized
        }                                              // humanoid bones, keyed by VRM humanoid
                                                       // bone name (e.g. "leftUpperArm")
   The frontend sends this once after the VRM is loaded, read from
   `vrm.humanoid.getNormalizedBoneNode(name).position` for every name in `VRMHumanBoneList`
   (missing → omit). The normalized rig has identity rest rotations, so these local
   positions are axis-aligned with avatar space.

5. `vt_set_seed(seed: number) -> void` — optional, forwards to `vt_set_synthetic_seed`.

## Event: `vt-frame` (Rust → webview, `app.emit("vt-frame", &frame)`)

    VtFrame {
      frameId: number,
      timestampMs: number,
      hips: [x, y, z],                                  // local position for normalized 'hips'
      bones: Record<string, [x, y, z, w]>,              // LOCAL (parent-relative) quaternions
                                                        // for normalized VRM humanoid bones
      expressions: Record<string, number>               // VRM expression preset name -> 0..1
    }

`bones` must contain at least: `hips, spine, chest, neck, head, leftUpperArm, leftLowerArm,
leftHand, rightUpperArm, rightLowerArm, rightHand, leftUpperLeg, leftLowerLeg, leftFoot,
rightUpperLeg, rightLowerLeg, rightFoot` and the 15 finger bones per hand:
`{thumbMetacarpal, thumbProximal, thumbDistal, indexProximal, indexIntermediate, indexDistal,
middleProximal, middleIntermediate, middleDistal, ringProximal, ringIntermediate, ringDistal,
littleProximal, littleIntermediate, littleDistal}` with `left`/`right` prefix.

`expressions` keys are VRM 1.0 preset names only: `blink, blinkLeft, blinkRight, happy, angry,
sad, relaxed, surprised, aa, ih, ou, ee, oh, lookUp, lookDown, lookLeft, lookRight, neutral`.
Omit weights below 0.01. All quaternions must be normalized (finite, unit length).

Emission rate: at most 30 Hz (emit when a new `frame_id` is seen and ≥33 ms since last emit).
If the tracker is not running, emit nothing. Do not emit while `vt_frame.valid == 0`.

### Retarget model (Rust)

- The solver works in avatar space: unproject pose landmarks, build target directions, and
  convert to LOCAL bone quaternions recursively:
  `q_world(b) = q_world(parent) * q_local(b)`, with
  `q_local(b) = shortest_arc(rest_dir(b), q_world(parent)^-1 * target_dir(b))`
  where `rest_dir(b)` is the direction from bone `b`'s rest position to its child's rest
  position in the normalized rig (child table: hips→spine, spine→chest, chest→neck,
  neck→head, left/rightUpperArm→LowerArm, LowerArm→Hand, Hand→MiddleProximal,
  each finger segment→next segment, UpperLeg→LowerLeg, LowerLeg→Foot, Foot→Toes;
  for leaves like `head` use `pos(b) - pos(parent)`).
- `hips` position: rest hips position + (calibrated pelvis displacement in avatar space).
- Landmarks: pose 0 nose, 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees,
  27/28 ankles; hand landmarks 0 wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, little 17-20.
- Smoothing: a hand-written 1€ filter (no external filter crate) applied to coefficients of
  the target directions / quaternion components, reset on start.
- Blendshape → preset mapping is in Rust (e.g. `blink` = avg of eyeBlinkLeft/Right,
  `happy` = avg mouthSmileLeft/Right, `aa` from jawOpen, `surprised` from eyeWide/browInnerUp,
  `angry` from browDown, `sad` from mouthFrown …). Keep it simple and defensible.

## Frontend behaviour

- Load `/models/sample.vrm` with `GLTFLoader` + `VRMLoaderPlugin`; `vrm.scene.updateMatrixWorld(true)`
  and `vrm.update(0)` before reading rest positions.
- Build the rig payload from normalized bone nodes and `invoke('vt_set_rig', { rig })`.
- `listen<VtFrame>('vt-frame', ...)`; each frame: for each bone in `bones`,
  `humanoid.getNormalizedBoneNode(name)?.quaternion.set(...q)`; set normalized hips position from
  `hips`; `expressionManager.resetValues()`, then `setValue(name, w)` for each expression;
  then `vrm.update(delta)`.
- Call `vt_start` after registration (button + auto-start attempt); `vt_stop` button; show status
  (backend name, running, camera select, fps / frame counter) in a small HUD.
- Browser-only fallback (when `window.__TAURI_INTERNALS__` is undefined, i.e. plain `bun run dev`
  in Firefox): run a tiny in-page procedural frame generator that produces the same `VtFrame`
  shape (arm wave, blink, jaw, smile) so the renderer can be verified without the native host.
  UI must show "browser preview (no host)" in that mode.

## Ownership (do not edit files outside your subtree)

- C++ branch: `src-tauri/cpp/**` only.
- Rust branch: `src-tauri/**` except `src-tauri/cpp/**` (Cargo.toml, build.rs, src/*.rs,
  tauri.conf.json, capabilities/, icons/).
- Frontend branch: `index.html`, `vite.config.ts`, `tsconfig.json`, `src/**`, `src/vite-env.d.ts`.
  Do NOT edit `package.json` / `bun.lock` (deps already installed: vue, three 0.188,
  @pixiv/three-vrm 3.6.1, @tauri-apps/api 2.13, vite, @vitejs/plugin-vue, typescript, vue-tsc,
  @types/three).

## Toolchain / environment notes

- No system rust: run cargo/rustc inside nix-shell:
  `nix-shell -p cargo rustc pkg-config openssl webkitgtk_4_1 gtk3 libsoup_3 glib gdk-pixbuf librsvg patchelf clang mold --run '<cmd>'`
  (cargo 1.99, rustc 1.99; crates.io sparse index + static.crates.io are reachable; crates.io
  web UI is 403 — that is expected). Limit parallelism if memory is tight (`CARGO_BUILD_JOBS=6`).
- JS: `bun` (repo has `node_modules` already). `bun run build` = `vite build`; typecheck with
  `bunx vue-tsc --noEmit` (script `check`).
- C++: `g++` (GCC 16) with `-std=c++17 -Wall -Wextra -Werror`; clang/mold also in nixpkgs.
  No MediaPipe/OpenCV/Bazel installed: the real MediaPipe backend is written behind a compile
  flag (`VT_BACKEND_MEDIAPIPE`) and must not break the default dependency-free build.
- Do not touch `/etc/nixos`, do not run `nixos-rebuild`, do not commit/push, do not download
  large things (disk is ~89 % full, ~33 G free; RAM tight).
- Scratch dir for temporary builds: `/home/e/.hermes/cache/scratch` (never the repo, except
  build outputs that are gitignored). `src-tauri/cpp/build/`, `dist/`, `src-tauri/target/` are
  gitignored.

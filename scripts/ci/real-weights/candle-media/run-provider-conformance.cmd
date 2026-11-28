call "%VCVARS%"
cargo test --locked -p candle-gen-z-image --features cuda --test integration conformance::z_image_conformance -- --ignored --nocapture || exit /b 1

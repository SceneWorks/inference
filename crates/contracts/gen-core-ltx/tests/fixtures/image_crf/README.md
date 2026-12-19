# LTX single-frame CRF conditioning reference

The RGB input files are deterministic synthetic patterns stored directly, including odd dimensions (65 × 49) and a detailed even image (72 × 56). Their paired output files were generated with the `preprocess`, `encode_single_frame` and `decode_single_frame` functions from `packages/ltx-pipelines/src/ltx_pipelines/utils/media_io/decode.py` in [Lightricks/LTX-2 at d1511477](https://github.com/Lightricks/LTX-2/tree/d151147788a9284cca791edc6ce898007e727fe6). The three original function definitions were loaded without the unrelated pipeline dependencies. The input is the fixture reshaped as uint8 HWC RGB, and the two SHAs per geometry correspond to CRF 18 and 33. `provenance.json` records the reference source SHA-256, PyAV and NumPy versions, codec library versions and output hashes.

SceneWorks' pinned imageio-ffmpeg 0.6.0 macOS FFmpeg 7.1 binary yielded exact RGB bytes for every case. System FFmpeg 9.0.1 yielded a maximum difference of three RGB channel values and mean at most 1.164 for odd geometry; the even cases were exact. The default CLI bicubic conversion failed to match the reference. Explicit bilinear conversion matches PyAV's conversion. The cross-version tolerance is at most three channel values and mean at most 1.2; set `LTX_CODEC_TEST_EXACT=1` when exercising the proven identical binary. The Windows imageio-ffmpeg build initially differed from the recorded Apple reference (max 10, mean 1.38683 for odd CRF 18). Windows uses a separately supplied PATH FFmpeg. The Windows CI lane independently encodes and decodes these identical inputs with pinned PyAV on that architecture and uses that local reference for the same RGB bounds. The generator reproduces all four recorded Apple SHA-256 values on Apple Silicon.

Run the shared RGB and backend tensor tests with the FFmpeg binary under test:

```sh
LTX_CODEC_TEST_FFMPEG=/path/to/ffmpeg cargo test --locked -p sceneworks-gen-core-ltx --test image_crf_golden -- --nocapture
LTX_CODEC_TEST_FFMPEG=/path/to/ffmpeg cargo test --locked -p mlx-gen-ltx --lib codec_true_conditioning_matches_upstream_golden -- --ignored --nocapture
LTX_CODEC_TEST_FFMPEG=/path/to/ffmpeg cargo test --locked -p candle-gen-ltx --lib codec_true_conditioning_matches_upstream_golden -- --ignored --nocapture
```

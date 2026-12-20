"""Independent pinned PyAV comparison for the LTX v1.2 conditioning algorithm."""

import hashlib
import io
from pathlib import Path
import sys

import av
import numpy as np


def reference(image: np.ndarray, crf: int) -> bytes:
    height, width = (dimension // 2 * 2 for dimension in image.shape[:2])
    rgb = image[:height, :width]
    with io.BytesIO() as movie:
        with av.open(movie, mode="w", format="mp4") as container:
            stream = container.add_stream(
                "libx264", rate=1, options={"crf": str(crf), "preset": "veryfast"}
            )
            stream.width, stream.height = width, height
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            container.mux(stream.encode(frame.reformat(format="yuv420p")))
            container.mux(stream.encode())
        encoded = movie.getvalue()
    with av.open(io.BytesIO(encoded)) as container:
        frame = next(container.decode(video=0))
        return frame.to_ndarray(format="rgb24").tobytes()


def main(output: Path) -> None:
    assert av.__version__ == "16.0.1" and np.__version__ == "2.2.6"
    print(f"PyAV {av.__version__}, NumPy {np.__version__}: {av.library_versions}")
    fixtures = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    for name, width, height in [("odd_chroma", 65, 49), ("even_detail", 72, 56)]:
        image = np.frombuffer((fixtures / f"{name}.rgb").read_bytes(), dtype=np.uint8)
        image = image.reshape(height, width, 3)
        for crf in (18, 33):
            filename = f"{name}_crf{crf}.rgb"
            pixels = reference(image, crf)
            (output / filename).write_bytes(pixels)
            golden = np.frombuffer((fixtures / filename).read_bytes(), dtype=np.uint8)
            delta = np.abs(np.frombuffer(pixels, dtype=np.uint8).astype(np.int16) - golden)
            print(f"{filename} {hashlib.sha256(pixels).hexdigest()} recorded-reference max={delta.max()} mean={delta.mean():.5f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

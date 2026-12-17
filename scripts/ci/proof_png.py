"""Bounded RGB PNG decoding for native proof previews."""
import struct
import zlib


def paeth(left: int, up: int, corner: int) -> int:
    estimate = left + up - corner
    return min((left, up, corner), key=lambda neighbor: abs(estimate - neighbor))


def decode_rgb_png(data: bytes, width: int, height: int, label: str) -> bytes:
    """Decode the bounded noninterlaced RGB8 PNG produced by the native helper."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{label} is missing its PNG signature")
    offset, compressed = 8, bytearray()
    finished_idat = False
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + size
        if end > len(data):
            raise ValueError(f"{label} contains a truncated PNG chunk")
        payload = data[offset + 8:end - 4]
        if zlib.crc32(kind + payload) != struct.unpack_from(">I", data, end - 4)[0]:
            raise ValueError(f"{label} PNG CRC mismatch")
        if offset == 8 and (kind != b"IHDR" or payload != struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)):
            raise ValueError(f"{label} has the wrong RGB8 dimensions or format")
        if kind == b"IHDR" and offset != 8:
            raise ValueError(f"{label} repeats its PNG header")
        if kind == b"IDAT":
            if finished_idat:
                raise ValueError(f"{label} has separated PNG data chunks")
            compressed.extend(payload)
        elif kind not in (b"IHDR", b"IEND") and not (kind[0] & 32):
            raise ValueError(f"{label} has an unsupported critical PNG chunk")
        elif compressed:
            finished_idat = True
        if kind == b"IEND":
            if size != 0 or end != len(data):
                raise ValueError(f"{label} has an invalid PNG terminator")
            break
        offset = end
    else:
        raise ValueError(f"{label} lacks a complete PNG terminator")

    stride = width * 3
    expected_size = height * (stride + 1)
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(compressed, expected_size + 1)
    except zlib.error as error:
        raise ValueError(f"{label} PNG data cannot be decompressed") from error
    if len(raw) != expected_size or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError(f"{label} PNG data has the wrong decoded length")
    pixels = bytearray()
    up = bytearray(stride)
    for offset in range(0, len(raw), stride + 1):
        mode = raw[offset]
        row = bytearray(raw[offset + 1:offset + stride + 1])
        if mode > 4:
            raise ValueError(f"{label} uses an invalid PNG row filter")
        for i in range(stride) if mode else ():
            left = row[i - 3] if i >= 3 else 0
            corner = up[i - 3] if i >= 3 else 0
            match mode:
                case 1:
                    prediction = left
                case 2:
                    prediction = up[i]
                case 3:
                    prediction = (left + up[i]) // 2
                case 4:
                    prediction = paeth(left, up[i], corner)
            row[i] = (row[i] + prediction) & 255
        pixels.extend(row)
        up = row
    return bytes(pixels)

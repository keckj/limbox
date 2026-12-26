#!/usr/bin/env python3
"""Slows down a zoom video by computing the frames in between.

    slow_zoom.py zoom.mp4 slow.mp4 --ratio 1.27 [--factor 10] [--panels 2] [--zoom-frames 300]

The frames of limbox_render --zoom share their centre and their spans form a
geometric sequence, of ratio (home span / final span)^(1 / (frames - 1)). A frame
in between is the previous one magnified, with the next one, sharper, over its
centre. --panels is for videos that show several zooms side by side. Frames after
the first --zoom-frames ones hold the final view and are kept as they are.

SPDX-License-Identifier: MIT
"""
import argparse
import json
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageFilter


def probe(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=width,height", "-of", "json", path])
    stream = json.loads(out)["streams"][0]
    return stream["width"], stream["height"]


def between(a, b, ratio, t):
    """The view at fraction t of the way from frame a to frame b."""
    if t == 0:
        return a
    w, h = a.size
    zoom = ratio**t
    crop = (w / 2 * (1 - 1 / zoom), h / 2 * (1 - 1 / zoom),
            w / 2 * (1 + 1 / zoom), h / 2 * (1 + 1 / zoom))
    out = a.resize((w, h), Image.BICUBIC, box=crop)
    # b covers the fraction s of the view: output (x, y) samples b at
    # ((x - w/2) / s + w/2, (y - h/2) / s + h/2).
    s = zoom / ratio
    sample = (1 / s, 0, w / 2 * (1 - 1 / s), 0, 1 / s, h / 2 * (1 - 1 / s))
    sharp = b.transform((w, h), Image.AFFINE, sample, Image.BICUBIC)
    # Feathered inside the area b covers; the margin vanishes as b fills the view.
    margin = 24 * (1 - t)
    inside = Image.new("L", (w, h), 0)
    ImageDraw.Draw(inside).rectangle(
        (w / 2 * (1 - s) + margin, h / 2 * (1 - s) + margin,
         w / 2 * (1 + s) - margin, h / 2 * (1 + s) - margin), fill=255)
    mask = inside.filter(ImageFilter.GaussianBlur(margin / 2))
    fade = min(1.0, 2 * t)
    mask = ImageChops.multiply(mask, Image.new("L", (w, h), int(255 * fade)))
    return Image.composite(sharp, out, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--ratio", type=float, required=True,
                        help="span of a frame over the span of the next one")
    parser.add_argument("--factor", type=int, default=10, help="how many times slower")
    parser.add_argument("--panels", type=int, default=1)
    parser.add_argument("--gap", type=int, default=8, help="pixels between panels")
    parser.add_argument("--zoom-frames", type=int, help="frames that zoom (default: all)")
    parser.add_argument("--crf", type=int, default=26)
    args = parser.parse_args()

    w, h = probe(args.source)
    panel = (w - args.gap * (args.panels - 1)) // args.panels
    boxes = [(i * (panel + args.gap), 0, i * (panel + args.gap) + panel, h)
             for i in range(args.panels)]

    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", args.source, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    writer = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-framerate", "30", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf",
         str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4",
         args.target],
        stdin=subprocess.PIPE)

    def read():
        data = reader.stdout.read(w * h * 3)
        return Image.frombytes("RGB", (w, h), data) if len(data) == w * h * 3 else None

    previous = read()
    index = 0
    while previous is not None:
        following = read()
        hold = args.zoom_frames is not None and index >= args.zoom_frames - 1
        for k in range(1 if hold else args.factor):
            if hold or following is None:
                frame = previous
            else:
                frame = previous.copy()
                for box in boxes:
                    part = between(previous.crop(box), following.crop(box), args.ratio,
                                   k / args.factor)
                    frame.paste(part, box[:2])
            writer.stdin.write(frame.tobytes())
        previous = following
        index += 1

    writer.stdin.close()
    if writer.wait() or reader.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()

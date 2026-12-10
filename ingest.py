"""Transcribe new audio/video files in media/ with Whisper.

Files that already have a transcript are skipped, so you can add lectures
over time. To add video links, create media/links.json:
    {"lecture1.mp4": "https://www.youtube.com/watch?v=..."}
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
MEDIA = ROOT / "media"
OUT = ROOT / "data" / "transcripts"
TYPES = {".mp3", ".mp4", ".wav", ".m4a", ".mkv", ".webm"}


def main():
    from faster_whisper import WhisperModel

    OUT.mkdir(parents=True, exist_ok=True)
    links_file = MEDIA / "links.json"
    links = json.loads(links_file.read_text()) if links_file.exists() else {}
    todo = [
        p for p in sorted(MEDIA.iterdir())
        if p.suffix.lower() in TYPES and not (OUT / f"{p.name}.json").exists()
    ]
    if not todo:
        print("Nothing new to transcribe.")
        return

    model = WhisperModel("base", device="cpu", compute_type="int8")
    for path in todo:
        print("Transcribing", path.name)
        segments, _ = model.transcribe(str(path))
        lecture = {
            "title": path.stem.replace("_", " "),
            "url": links.get(path.name, ""),
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
        }
        (OUT / f"{path.name}.json").write_text(
            json.dumps(lecture, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

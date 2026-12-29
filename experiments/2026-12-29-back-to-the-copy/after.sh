cd "$(dirname "$0")"
JOBS=6 nice ~/know-the-next-step/venv/bin/python losers.py 6 60 ~/know-the-next-step/edits.ids.jsonl > ../out/losers-edits.txt 2>&1
JOBS=6 nice ~/know-the-next-step/venv/bin/python losers.py 6 60 ~/know-the-next-step/recorded.ids.jsonl > ../out/losers-ours.txt 2>&1
JOBS=6 nice ~/know-the-next-step/venv/bin/python places.py 6 ~/know-the-next-step/edits.ids.jsonl > ../out/places-edits.txt 2>&1
JOBS=6 nice ~/know-the-next-step/venv/bin/python places.py 2 ~/know-the-next-step/recorded.ids.jsonl > ../out/places-ours.txt 2>&1
JOBS=6 nice ~/know-the-next-step/venv/bin/python places.py 30 ../out/four-a.ids.jsonl > ../out/places-four.txt 2>&1

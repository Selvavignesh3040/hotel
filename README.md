# Hotel operator
    export HOTEL_KEY=...            # Windows PowerShell: $env:HOTEL_KEY="..."
    export ANTHROPIC_API_KEY=...    # optional
    python hotel.py
Loop: read events, merge with the hourly booking report, assign rooms, answer messages, repair, clean.

During a notice, edit overrides.json (re-read every loop):
blocked_rooms, move_staying, no_clean, force ({"booking_id": "room"}), pause (stops all actions).

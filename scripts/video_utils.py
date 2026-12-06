"""Video/timestamp helpers for the final motion localizer."""
import json, subprocess

def ordered_pts(path):
    """Read decoded frame timestamps so metrics use video time rather than filenames."""
    data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json',
                str(path)], text=True))
    return [float(r['best_effort_timestamp_time']) for r in data['frames'] if 'best_effort_timestamp_time' in r]

def longest(t, valid, gap=0.2):
    """Measure the longest uninterrupted sequence of valid timestamps."""
    longest_run = 0.0
    run_start = None
    previous_time = None
    for timestamp, is_valid in zip(t, valid):
        if not is_valid:
            run_start = None
            previous_time = None
            continue
        if run_start is None or timestamp - previous_time > gap:
            run_start = timestamp
        longest_run = max(longest_run, timestamp - run_start)
        previous_time = timestamp
    return longest_run

"""Check final-package imports, commands' inputs and dashboard asset paths."""
from pathlib import Path
from html.parser import HTMLParser
import json
import re
from urllib.parse import unquote, urlsplit
from submission_runtime import ROOT, load_science


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(v for k,v in attrs if k in ['src','href'] and v)


def resolve(base, link):
    u = urlsplit(link)
    if u.scheme or not u.path:
        return
    p = (base/unquote(u.path)).resolve()
    assert p.is_relative_to(ROOT) and p.exists(), (base, link)


def main():
    files = [p for p in ROOT.rglob('*.py') if not any(x.startswith('.venv') for x in p.parts)]
    for p in files:
        compile(p.read_text(), str(p), 'exec')
    modules = load_science()
    for m in modules:
        assert Path(m.__file__).resolve().is_relative_to(ROOT)
    from swimmetrics_cv import geometry, lanes
    assert callable(geometry.fit_metric) and callable(lanes.detect_lanes)
    web = ROOT/'outputs/final'
    links = Links()
    links.feed((web/'index.html').read_text())
    for value in links.links:
        resolve(web, value)
    sessions = json.loads((web/'session_manifest.js').read_text().split('=',1)[1].strip().rstrip(';'))
    assert len(sessions) == 3
    videos = set()
    for session in sessions:
        for key in ['video','data']:
            resolve(web, session[key])
        videos.add((web/session['video']).resolve())
        d = json.loads((web/session['data']).read_text().split('=',1)[1].strip().rstrip(';'))
        assert len(d['frames']) == session['frames']
    assert videos == {p.resolve() for p in ROOT.rglob('*.mp4')}
    for p in [ROOT/'README.md', ROOT/'AI_USE.md', ROOT/'ATTRIBUTIONS.md', ROOT/'SUBMISSION_MANIFEST.md']:
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            resolve(p.parent, link)
    assert (ROOT/'configs/pool_geometry.json').is_file()
    from zipfile import ZipFile
    with ZipFile(ROOT/'supporting_materials/final_presentation.pptx') as presentation:
        assert presentation.testzip() is None
        assert len([name for name in presentation.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', name)]) == 10
    print(f'PASS: {len(files)} Python files compile; imports, three sessions, three videos and local links resolve.')


if __name__ == '__main__':
    main()

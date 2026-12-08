# Web app checks that need no models: the static-file paths stay inside their folders, and two writers of one job do not lose each other's changes.
import os, sys, threading, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'webapp'))
import server

def test_paths_stay_inside_their_folders():
    h = server.H.__new__(server.H)
    for bad in ('/ldraw/../server.py', '/data/../../etc/passwd', '/../README.md', '/ldraw/..%2f..%2fREADME.md'):
        assert not os.path.exists(h.translate_path(bad)), bad
    assert h.translate_path('/').endswith(os.path.join('static', 'index.html'))

def test_two_writers_keep_both_changes(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(server, 'DATA', d); i = '20260101-000000-000'; os.makedirs(os.path.join(d, i)); server.put_job(dict(id=i, status='running', note=''))
        a = threading.Thread(target=lambda: [server.update_job(i, status='done') for _ in range(200)]); b = threading.Thread(target=lambda: [server.update_job(i, note='hello') for _ in range(200)])
        a.start(); b.start(); a.join(); b.join(); j = server.get_job(i)
        assert j['status'] == 'done' and j['note'] == 'hello'

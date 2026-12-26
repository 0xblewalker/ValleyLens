"""Build the Windows x64 standalone release in a clean Python 3.11 venv."""
import sys
from studio import mark
from pathlib import Path
from subprocess import run
from importlib.metadata import distribution

base=Path(__file__).resolve().parent
def build():
    notices=[(base/'LICENSE').read_text('utf8'),(base/'windows-capture-LICENSE.txt').read_text('utf8')]
    for package in ('numpy','opencv-python','pillow'):
        dist=distribution(package)
        for f in dist.files:
            if '.dist-info/' in str(f) and f.name.upper().startswith(('LICENSE','COPYING','NOTICE')):
                notices.append(package+' '+dist.version+'\n'+Path(dist.locate_file(f)).read_text('utf8',errors='replace'))
    notices.append((Path(sys.base_prefix)/'LICENSE.txt').read_text('utf8'))
    work=base/'build'
    work.mkdir(exist_ok=True)
    (work/'Notices.txt').write_text('\n\n'.join(notices),encoding='utf8')
    mark().save(work/'valley.ico')
    run([sys.executable,'-m','PyInstaller','--noconfirm','--onefile','--windowed','--noupx',
         '--icon',str(work/'valley.ico'),'--name','ValleyLens-0.6.0','--specpath','build','--add-data',str(base/'boundaries.json')+';.',
         '--add-data',str(work/'Notices.txt')+';.','--hidden-import','PIL._tkinter_finder',
         '--exclude-module','matplotlib','--exclude-module','pytest','app.py'],cwd=base,check=True)

if __name__=='__main__':build()


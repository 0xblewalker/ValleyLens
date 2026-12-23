"""Read PetitMaker terrain-sheet v1 cell values, without running Excel."""
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile, BadZipFile
import zlib
import numpy as np

def address(ref):
    match=re.fullmatch(r'\$?([A-Z]{1,3})\$?([1-9][0-9]{0,6})',ref.upper())
    if not match:raise ValueError('地形表的单元格位置无效')
    col=0
    for c in match[1]:col=col*26+ord(c)-64
    return col,int(match[2])

def xml(book,name):
    if book.getinfo(name).file_size>10_000_000:raise ValueError('Excel 工作表过大')
    data=book.read(name)
    if b'<!' in data or b'\x00' in data:raise ValueError('工作表包含不支持的 XML 声明')
    return ET.fromstring(data)

def rows(book,name,strings):
    for node in xml(book,name).iterfind('.//{*}sheetData/{*}row'):
        row={}
        for c in node.findall('{*}c'):
            col,y=address(c.get('r',''))
            if c.find('{*}f') is not None:raise ValueError('不支持带公式的图纸，请使用工坊原始导出')
            value=c.findtext('{*}v','')
            if c.get('t')=='inlineStr':value=''.join(t.text or '' for t in c.iterfind('.//{*}t'))
            if c.get('t')=='s':
                if not value.isdecimal():raise ValueError('Excel 文本索引有误')
                value=strings[int(value)]
            if value:row[col]=(y,value.strip())
        yield row

def read(path,width,height,islands):
    if Path(path).stat().st_size>16_000_000:raise ValueError('Excel 文件过大')
    try:
        with ZipFile(path) as book:
            if len(book.infolist())>256 or sum(i.file_size for i in book.infolist())>24_000_000:
                raise ValueError('Excel 文件解压后过大')
            links={r.get('Id'):r.get('Target') for r in xml(book,'xl/_rels/workbook.xml.rels')
                   if r.get('Type','').endswith('/worksheet') and r.get('TargetMode')!='External'}
            sheets={}
            for s in xml(book,'xl/workbook.xml').findall('.//{*}sheet'):
                rel=links[s.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')]
                sheets[s.attrib['name']]=posixpath.normpath(posixpath.join('xl',rel)).lstrip('/')
            if not 2<=len(sheets)<=16:raise ValueError('缺少谷地工坊地形表或信息表')
            strings=[]
            if 'xl/sharedStrings.xml' in book.namelist():
                strings=[''.join(t.text or '' for t in si.iterfind('.//{*}t'))
                         for si in xml(book,'xl/sharedStrings.xml')]
            for name in sorted(sheets.values(),key=lambda n:book.getinfo(n).file_size):
                info={r[1][1]:r[2][1] for r in rows(book,name,strings) if 1 in r and 2 in r}
                if info.get('format')=='petitmaker-terrain':break
            else:raise ValueError('请从谷地工坊导出 Excel 地形图，保留信息表')
            if info['version']!='1' or info['planet'] not in islands:
                raise ValueError('地形表版本或星球暂不支持')
            col0,row0=address(info['grid'])
            x0,y0,nx,ny=(int(info[k]) for k in ('x','y','columns','rows'))
            if not (0<nx<=1024 and 0<ny<=1024 and -nx<x0<width and -ny<y0<height):
                raise ValueError('地形表范围无效')
            h=np.zeros((height,width),np.uint8)
            wet=np.zeros_like(h,dtype=bool)
            for row in rows(book,sheets[info['sheet']],strings):
                for col,(r,text) in row.items():
                    x,y=col-col0+x0,r-row0+y0
                    if not (0<=x<width and 0<=y<height and x0<=x<x0+nx and y0<=y<y0+ny):continue
                    value=re.sub(r'[▲▼▶◀\s]','',text)
                    if not value:continue
                    m=re.fullmatch(r'(~?)(10|[1-9])',value)
                    if not m:raise ValueError(f'地形表 X{x} Y{y} 的层号无法识别')
                    h[y,x]=int(m[2])-1
                    wet[y,x]=bool(m[1])
            return info['planet'],h,wet
    except (ET.ParseError,BadZipFile,TypeError,RuntimeError,zlib.error,LookupError,EOFError) as exc:
        raise ValueError('无法读取 Excel 地形图，请重新从谷地工坊导出') from exc


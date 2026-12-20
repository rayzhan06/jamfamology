# 統一背景：unify.py 去背資料夾 輸出資料夾
# jennings test push
import sys,os
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageFilter,ImageChops
BG=(243,240,236);N=900;BOX=(740,780)   # 背景色、輸出尺寸、衣服最大範圍
def one(a):
    src,dst=a
    im=Image.open(src).convert('RGBA');al=im.getchannel('A')
    bb=al.point(lambda v:255 if v>40 else 0).getbbox();im=im.crop(bb)
    k=min(BOX[0]/im.width,BOX[1]/im.height);im=im.resize((round(im.width*k),round(im.height*k)),Image.LANCZOS)
    x,y=(N-im.width)//2,(N-im.height)//2
    c=Image.new('RGB',(N,N),BG);m=Image.new('L',(N,N));m.paste(im.getchannel('A'),(x,y))
    sh=ImageChops.offset(m,0,10).filter(ImageFilter.GaussianBlur(14)).point(lambda v:int(v*.22))
    c.paste((70,52,40),(0,0),sh);c.paste(im.convert('RGB'),(x,y),im.getchannel('A'));c.save(dst,quality=84,optimize=True)
if __name__=='__main__':
    A,B=sys.argv[1:3]
    with ProcessPoolExecutor(4) as p: list(p.map(one,[(f'{A}/{f}',f'{B}/{f[:-4]}.jpg') for f in sorted(os.listdir(A)) if f.endswith('.png')]))

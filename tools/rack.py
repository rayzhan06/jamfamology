# 衣桿圖：rack.py 去背資料夾 輸出資料夾
# 兩種圖的第 0 列都是「衣架頂點」，頁面上的鉤子就接在這一點
#   fNN.webp 正面，頂點在水平正中央
#   sNN.webp 側掛，頂點在寬度 HX 處；衣身和袖子分兩層，由正面照的右半邊取布料
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageFilter,ImageDraw,ImageChops
ids='66 43 71 20 40 98 84 59 88 17 23 46 44 50 51 01 63 09 22 82 07 24 26 27 97'.split()
SHORT=set('66 71 84 46 44 22 09 97'.split())             # 短袖
WHITE=set('71 17 23 44 51 01 09 22 07 24'.split())       # 白色塑膠衣架，染成木色
PALE={'71','44','51'}                                      # 衣服本身也很淺，染色條件要嚴一點
TRIM={'71':.885,'44':.885,'07':.945,'24':.94,'98':.95,'27':.97}   # 圓弧下襬或殘留陰影，側掛時收掉
H=620;W=210;G=30;HX=.44;WOOD=np.array([216,180,132.])
# 領型：沒列到的是圓領
KIND={**dict.fromkeys('43 71 98 17 23 46 44 01 09 24 27'.split(),'shirt'),**dict.fromkeys('88 07 26'.split(),'stand'),**dict.fromkeys('59 50 82'.split(),'cowl')}
def smooth(v,n):
    p=np.pad(v,(n,n),mode='edge');return np.convolve(p,np.ones(2*n+1)/(2*n+1),'valid')
def curve(u,pts,n=7):
    x,y=zip(*pts);return smooth(np.interp(u,x,y),n)
def noise(rng,h,w,sy,sx):
    z=Image.fromarray(rng.normal(size=(max(4,int(h/sy)),max(4,int(w/sx)))).astype('float32')).resize((w,h),Image.BICUBIC)
    z=np.array(z);return z/z.std()
def apex(op,top):
    y=top
    while y>0 and op[y].sum()>=.045*op.shape[1]: y-=1
    y+=1;return y,int(np.where(op[y])[0].mean())
def wood(a,ay,ax,k,pale):
    """從頂點往外找相連的白色塑膠，換成木頭色"""
    rgb=a[...,:3];mx,mn=rgb.max(2),rgb.min(2);ok=((mx>222)&((mx-mn)<.05*mx) if pale else (mx>165)&((mx-mn)<.13*mx))&(a[...,3]>60)
    h,w=ok.shape;x0,x1=max(0,ax-int(95/k)),min(w,ax+int(95/k));y1=min(h,ay+int(62/k))
    seen=np.zeros_like(ok);q=deque((ay+j,x) for j in range(int(26/k) if pale else 5) for x in range(x0,x1) if ok[ay+j,x] and abs(x-ax)<(40 if pale else 14)/k)
    for p in q: seen[p]=1
    while q:
        y,x=q.popleft()
        for yy,xx in((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if ay<=yy<y1 and x0<=xx<x1 and ok[yy,xx] and not seen[yy,xx]: seen[yy,xx]=1;q.append((yy,xx))
    m=np.array(Image.fromarray((seen*255).astype('uint8')).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.7)))[...,None]/255
    a[...,:3]=rgb*(1-m)+(mx[...,None]/240*WOOD)*m
def tile(g,cx,med,low=.5,left=False):
    """在胸口附近找最平整的一塊布（避開口袋、標誌、拉鍊、縫隙），鏡射鋪滿"""
    h=int(.1*H);w=int(.3*med);lum=g[...,:3].mean(2);best=None
    sm=np.array(Image.fromarray(lum.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(5))).astype(float)
    for y in range(int(.15*H),int(low*H),8):
        for f in(-.66,-.6,-.54,-.48,-.42,.12,.18,.24,.3,.36):
            if left and f>-.4: continue
            x=int(cx+f*med);q=g[y:y+h,x:x+w]
            if q.shape[:2]!=(h,w) or q[...,3].min()<250: continue
            v=sm[y:y+h,x:x+w];d=lum[y:y+h,x:x+w];c=v.std()+.35*(np.percentile(d,50)-np.percentile(d,1))+.35*np.abs(q[...,:3].mean((0,1))-np.median(g[int(.15*H):int(.4*H),int(cx-.5*med):int(cx+.5*med),:3],(0,1))).mean()
            if best is None or c<best[0]: best=(c,y,x)
    _,y,x=best;p=g[y:y+h,x:x+w,:3]
    p=np.array(Image.fromarray(p.clip(0,255).astype('uint8')).resize((max(8,int(p.shape[1]*.62)),p.shape[0]),Image.LANCZOS)).astype(float)
    p=np.concatenate([p,p[::-1]],0);p=np.concatenate([p,p[:,::-1]],1)
    return np.tile(p,(H//p.shape[0]+2,W//p.shape[1]+2,1))[:H+G,:W]
def spline(pts,close=True,n=10):
    P=np.array(pts,float);N=len(P);o=[]
    for i in range(N if close else N-1):
        a,b,c,d=[P[j%N] if close else P[min(max(j,0),N-1)] for j in(i-1,i,i+1,i+2)]
        for s in np.arange(n)/n: o.append(.5*(2*b+(c-a)*s+(2*a-5*b+4*c-d)*s*s+(3*b-a-3*c+d)*s**3))
    return o if close else o+[P[-1]]
Z=4
def shape(pts,line=0):
    """座標以領口原點為 (x,y)，回傳 0–1 遮罩"""
    im=Image.new('L',(W*Z,(H+G)*Z));q=[(x*Z,(y+G)*Z) for x,y in pts];d=ImageDraw.Draw(im)
    if line: d.line(q,fill=255,width=max(1,round(line*Z)),joint='curve')
    else: d.polygon(q,fill=255)
    return np.array(im.resize((W,H+G),Image.BOX)).astype(float)/255
def blur(m,s): return np.array(Image.fromarray((m*255).clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(s))).astype(float)/255
def over(o,col,a):
    a=a[...,None];b=o[...,3:]/255;n=a+b*(1-a)
    o[...,:3]=np.where(n>0,(col*a+o[...,:3]*b*(1-a))/np.maximum(n,1e-6),o[...,:3]);o[...,3:]=n*255
def cowl(o,tx,hole):
    """帽 T 側掛：帽子從領口前緣繞到背後，是一整圈有厚度、往後下方堆疊的布"""
    c=lambda p,u:np.stack([np.interp(u,np.linspace(0,1,len(q)),q) for q in np.array(spline(p,False),float).T],-1)
    T=[(65,13),(72,16.5),(84,17.5),(97,15.5),(109,10),(117,3),(126,-1),(137,1)]                  # 帽口
    B=[(61,23),(68,37),(83,49),(102,58),(122,65),(141,70),(157,71),(168,63)]                      # 帽子和衣身的交界
    u=np.linspace(0,1,260);v=np.linspace(0,1,150)[:,None];a,b=c(T,u),c(B,u)
    x=a[:,0]*(1-v)+b[:,0]*v+4*v*(1-v)*u**3*7;y=a[:,1]*(1-v)+b[:,1]*v-4*v*(1-v)*u**3*7
    ring=list(zip(x[0],y[0]))+list(zip(x[:,-1],y[:,-1]))+list(zip(x[-1],y[-1]))[::-1]
    m=shape(ring)*(1-hole)
    # 布面先去掉大塊明暗（拼接的重複花紋），只留布紋
    lum=tx.mean(2);low=np.maximum(blur(np.clip(lum/255,0,1),4)*255,8);base=np.median(lum[G:G+90,60:170]);tx=tx*(base*.97/low)[...,None];deep=1+.55*np.clip((120-base)/60,0,1)
    # 摺：前面收緊、往後散開
    uu=np.broadcast_to(u,x.shape);vv=np.broadcast_to(v,x.shape)
    f=.98+.10*np.sin(np.pi*np.clip(vv*1.1,0,1))-.26*np.clip((vv-.86)/.14,0,1)**2
    for at,sl,wd,dp,u0,u1 in((.30,.10,.050,.30,.02,.80),(.58,-.08,.060,.34,.16,1.1),(.78,-.16,.045,.20,.42,1.1),(.13,.20,.04,.16,.45,1.1)):
        dp=dp*deep;d=vv-at-sl*uu-.03*np.sin(uu*7+at*9);k=np.clip((uu-u0)/.22,0,1)*np.clip((u1-uu)/.22,0,1);wd=wd*(.8+.6*uu)
        f=f*(1-k*dp*np.where(d<0,np.exp(-(d/(wd*1.5))**2),np.exp(-(d/(wd*.6))**2)))*(1+k*dp*.42*np.exp(-((d-wd*1.5)/wd)**2))
    f=f*np.interp(uu,[0,.25,.6,.9,1],[.74,.90,1.04,1.02,.80])
    f=f*(1-.22*np.exp(-((vv-.075)/.012)**2)*np.clip((.8-uu)/.2,0,1))                              # 帽口車線
    num=np.zeros((H+G,W));den=np.zeros((H+G,W));ix=np.clip(x.round().astype(int),0,W-1);iy=np.clip((y+G).round().astype(int),0,H+G-1)
    np.add.at(num,(iy,ix),f);np.add.at(den,(iy,ix),1)
    def soft(z):
        z=np.pad(z,2,mode='edge');return sum(w1*w2*z[2+i:z.shape[0]-2+i,2+j:z.shape[1]-2+j] for i,w1 in zip((-1,0,1),(.25,.5,.25)) for j,w2 in zip((-1,0,1),(.25,.5,.25)))
    f=soft(num)/np.maximum(soft(den),1e-6);f=np.where(f>.2,f,.85)
    sd=np.roll(blur(m,4.5),(5,-2),(0,1))*(1-m);o[...,:3]*=(1-.5*sd*(1-hole))[...,None]
    over(o,tx*f[...,None],m);lip=shape(list(zip(x[0],y[0]))[8:200],1.5)*m;o[...,:3]*=(1+.14*lip)[...,None]
def neck(body,tx,kind,rng):
    """後領內側 → 木衣架 → 衣身 → 前領，依序疊起來"""
    yy,xx=np.mgrid[0:H+G,0:W]+.5;yy=yy-G
    cx=91;cy,rx,ry={'shirt':(1,24,7),'stand':(-1,24,7),'hood':(8,25,8),'cowl':(8,25,8)}.get(kind,(7,26,8))
    mid=lambda x:cy-(x-cx)*.17
    def arc(sign,ex=0,dy=0,a=0,b=1):
        x=cx+(rx+ex)*np.cos(np.linspace(np.pi*(1-a),np.pi*(1-b),40));z=np.sqrt(np.clip(1-((x-cx)/(rx+ex))**2,0,1))
        return list(zip(x,mid(x)+sign*(ry+ex*.75)*z+dy))
    o=np.zeros((H+G,W,4));out=lambda c,m:over(o,c,m)
    hole=shape(arc(-1)+arc(1)[::-1])
    # 後領：內側較暗，上緣有厚度
    up={'shirt':3,'stand':3}.get(kind,2)
    back=shape(arc(-1,1.5,-up)+arc(1)[::-1])
    out(tx*(.40+.22*np.clip((mid(xx)+ry-yy)/(2*ry),0,1))[...,None],back)
    out(tx*.82,shape(arc(-1,.8,-up+1),2.4))
    # 木衣架（側面），往下伸進領口
    hw=5.6+(yy+G)*.16;c=HX*W;e=(xx-c)/hw
    a=np.clip(hw-np.abs(xx-c)+.5,0,1)*np.clip(hw-3+(yy+G)*1.1-np.abs(xx-c),0,1)*(yy<cy+ry+3)
    sh=np.interp(e,[-1,-.3,.4,.5,1],[.92,1.06,1,.84,.74])*(1-.45*np.clip((yy-cy+ry+3)/(2*ry),0,1))
    out(WOOD*sh[...,None],a)
    # 衣身：開口以上全部清掉
    z=np.sqrt(np.clip(1-((xx-cx)/rx)**2,0,1));body=body.copy();body[...,3]*=np.clip(yy-(mid(xx)+np.where(np.abs(xx-cx)<rx,ry*z,0))-1,0,1)
    inner=lambda m:np.minimum(m,1-hole)
    def cast(m,s,dx,dy,k):
        d=np.roll(blur(m,s),(dy,dx),(0,1))*(1-m);body[...,:3]*=(1-k*d)[...,None]
    cyl=np.interp((xx-cx)/(rx+9),[-1,-.6,0,.55,1],[.66,.86,1.02,1.08,.8])
    if kind=='shirt':
        # 翻領：後高前低，領尖落在左前方
        leaf=shape(spline(arc(1)[::-1][::6],False,4)+spline([(64,6),(57,20),(55,38),(60,50)],False)+spline([(60,50),(76,37),(96,28),(114,22),(127,17)],False)+spline([(127,17),(124,6),(116,-3)],False))
        leaf=inner(leaf);cast(leaf,3.2,0,4,.55);out2=(tx*(cyl*(1.06-.004*np.clip(yy,0,50)))[...,None],leaf)
        seam=shape(spline([(62,46),(77,34.5),(96,25.5),(113,19.5),(125,14.5)],False),.8)*.16
        edge=shape(spline([(60,50),(76,37),(96,28),(114,22),(127,17)],False),1.1)*.35
        rim=shape(arc(1,.8,.6),1.6)*.18
    elif kind=='stand':
        h=19;m=inner(shape(arc(1)[::-1]+[(cx-rx,mid(cx-rx))]+[(x,y) for x,y in arc(1,5,h)]+[(cx+rx,mid(cx+rx))]))
        cast(m,3,0,3,.4);out2=(tx*(cyl*1.03)[...,None],m);edge=shape(arc(1,5,h),1.2)*.4;seam=shape(arc(1,4.6,h-2.5),.7)*.14;rim=shape(arc(1,.8,.8),1.6)*.2
    else:
        w=8 if kind not in('hood','cowl') else 6
        m=inner(shape(arc(-1,w*.45,w*.5)+arc(1,w*.45,w*.62)[::-1]));cast(m,2.2,0,2,.3);out2=(tx*(cyl*1.02)[...,None],m)
        edge=shape(arc(1,w*.45,w*.62)[2:-2],1)*.3;rim=shape(arc(1,.7,.4),1.3)*.15
        seam=sum(shape([(x0,y0),(x1,y1)],.6) for (x0,y0),(x1,y1) in list(zip(arc(1,.5,1),arc(1,w*.4,w*.55)))[2:-2:2])*.12   # 羅紋
    over(o,body[...,:3],body[...,3]/255)
    if kind=='hood':
        # 帽子垂在背後，堆出幾道褶
        hood=inner(shape(spline([(98,14),(108,3),(119,0),(131,8),(144,24),(155,45),(158,62),(147,70),(131,66),(115,54),(102,38),(94,24)])))
        sd=np.roll(blur(hood,5),(5,-1),(0,1))*(1-hood);o[...,:3]*=(1-.42*sd)[...,None]
        f=.74+.28*blur(hood,7)
        for k,w2,pts in((.30,5,[(103,20),(117,32),(133,44),(149,56)]),(.22,4,[(114,6),(128,18),(141,34),(151,50)])):
            c=blur(shape(spline(pts,False),w2),3);f=f*(1-k*c)*(1+.10*np.roll(c,6,0))
        over(o,tx*f[...,None],hood)
    if kind=='cowl': cowl(o,tx,hole);return o
    over(o,*out2);o[...,:3]*=(1-np.clip(edge+seam+rim,0,.6))[...,None]
    return o
def row(g,y,xs,q):
    p=np.clip(q,0,1)*(len(xs)-1);j=p.astype(int);j2=np.minimum(j+1,len(xs)-1);z=(p-j)[:,None]
    return g[y,xs[j],:3]*(1-z)+g[y,xs[j2],:3]*z
# 落肩短袖，側掛時整片袖子另外鋪：肩線上端、腋下、袖口上角、袖口下角（x 從右緣往左算，y 從領口算）
TEE={'84':((161,84),(186,289),(1,158),(73,300)),'71':((93,113),(106,131),(11,294),(73,357)),
     '22':((47,124),(73,160),(6,304),(56,346)),
     '09':((132,78),(212,78),(132,199),(212,199))}         # 09 直條紋：袖子在照片裡是斜的，改取胸口條紋筆直的布
DROPTO={'84':.455,'71':.49,'09':.475,'22':.46}                              # 袖口垂到衣長的哪裡
def tee_sleeve(i,g,tx,out,s,r,L):
    P0,P1,P2,P3=[np.array((g.shape[1]-x,y),float) for x,y in TEE[i]]
    X=np.arange(W)+.5;top=int(.05*H)
    for y in range(top,L+14):
        yy=min(y,H-1);x0,x1=s[min(yy,L)]*W,r[min(yy,L)]*W;m=(X>x0-1)&(X<x1+1);q=np.clip((X[m]-x0)/(x1-x0),0,1)
        # 袖子對折線在 q=.66：左邊是前片，右邊繞到後面
        n=.09+np.sqrt(np.where(q<.66,(.66-q)/.66*.84,(q-.66)/.34*.36)**2+.05**2)-.05;seam=.135*H+.10*H*np.clip((.66-q)/.66,0,1)**1.9+.035*H*np.clip((q-.66)/.34,0,1)**2
        e=L-11*(2*q-1)**2+5*q;u=(y-seam)/(e-seam);v=np.clip(u,0,1)[:,None]*.985
        A=P0+(P1-P0)*n[:,None];B=P2+(P3-P2)*n[:,None];p=A+(B-A)*v
        a0=np.clip(p[:,0],0,g.shape[1]-2);b0=np.clip(p[:,1],0,H-2);j=a0.astype(int);k=b0.astype(int);fx=(a0-j)[:,None];fy=(b0-k)[:,None]
        c=((g[k,j]*(1-fx)+g[k,j+1]*fx)*(1-fy)+(g[k+1,j]*(1-fx)+g[k+1,j+1]*fx)*fy)[:,:3]
        z=np.clip((y-seam+2)/5,0,1)[:,None];c=c*z+tx[yy+G,m]*(1-z)
        k=np.clip((y/H-.06)/.12,0,1);sh=np.interp(q,[0,.08,.25,.5,.72,.9,1],[.62,.84,1.0,1.1,1.04,.88,.66])*k+(1-k)*np.interp(q,[0,.6,1],[.97,1.02,.8])
        # 從肩頭往袖口散開的垂墜摺
        w=np.clip(u*1.6,0,1);spread=(q-.6)/(.55+.45*np.clip(u,0,1))
        for at,wd,dp in((-.60,.12,.15),(-.22,.10,.08),(.30,.11,.12)):
            d=(spread-at-.05*np.sin(3*np.clip(u,0,1)+at*5))/wd;sh=sh*(1-w*dp*np.exp(-d*d))*(1+w*dp*.55*np.exp(-(d-1.9)**2))
        sh=sh*(1-.22*np.exp(-((y-seam)/2.2)**2))*(1-.28*np.clip((y-e+5)/5,0,1))
        if i=='09': sh=sh*(1-.2*np.exp(-((y-e+11)/1.1)**2))*(1+.07*np.exp(-((y-e+8)/1.5)**2))      # 袖口車線
        al=np.clip(np.minimum((X[m]-x0)/(1+5*(1-k)),x1-X[m])+.5,0,1)*np.clip(e-y,0,1)*np.clip((y-top)/14,0,1)
        o=out[y+G];o[m,:3]*=(1-.5*np.clip(1-(y-e)/13,0,1)*(y>=e-1))[:,None]        # 袖口落在衣身上的影子
        al=al[:,None];o[m,:3]=o[m,:3]*(1-al)+c*sh[:,None]*al;o[m,3:]=255*(al+o[m,3:]/255*(1-al))
# 長袖和衣身貼在一起、自動分不開的：袖子內緣在照片裡的位置 (y 從領口算, x)，以及袖口結束的 y；
# 需要時再加：衣身右緣、袖子外緣、肩膀布料過渡到袖子的 (起點, 長度)
INNER={'20':([(0,470),(110,468),(150,462),(225,457),(340,442),(460,424),(525,411),(620,409)],596),
       '98':([(0,384),(90,380),(152,375),(252,369),(325,363),(402,357),(456,349),(520,334),(561,325),(620,322)],602,
             [(0,372),(100,360),(220,354),(288,349),(361,343),(425,336),(479,329),(561,322),(620,322)],
             [(0,436),(400,436),(455,422),(475,413),(556,386),(572,384),(608,375)],(62,90)),
       '59':([(0,440),(130,440),(200,443),(250,454),(300,473),(338,487),(360,484),(400,472),(450,466),(500,461),(540,454),(560,450),(585,460),(620,478)],611,
             [(0,440),(200,440),(250,450),(300,468),(340,484),(400,470),(450,464),(500,458),(540,446),(620,440)],
             [(0,549),(620,549)],(70,110)),
       '50':([(0,384),(150,384),(200,377),(230,371),(265,365),(300,361),(350,357),(385,356),(405,361),(450,380),(500,404),(550,437),(590,464),(620,480)],592,
             [(0,380),(150,375),(230,366),(300,356),(385,350),(450,372),(500,398),(620,400)],
             [(0,523),(620,523)],(70,110)),
       '51':([(0,424),(150,424),(200,428),(260,431),(300,441),(350,457),(385,457),(450,449),(500,465),(540,482),(565,474),(590,475),(620,482)],611,
             [(0,410),(200,405),(250,412),(300,428),(350,438),(450,430),(500,424),(560,410),(620,405)],
             [(0,542),(620,542)],(424,30)),
       '63':([(0,464),(130,466),(200,476),(260,484),(340,486),(380,481),(410,477),(450,482),(500,492),(550,505),(590,518),(620,524)],592,
             [(0,445),(200,448),(260,458),(300,466),(350,474),(450,474),(500,478),(620,476)],
             [(0,585),(620,585)],(250,130)),
       '17':([(0,424),(170,424),(200,434),(300,450),(370,464),(420,461),(500,459),(550,456),(580,448),(620,444)],592,
             [(0,405),(100,405),(200,420),(300,438),(400,448),(520,446),(560,432),(620,426)],
             [(0,512),(620,512)],(400,80)),
       '23':([(0,403),(100,403),(230,418),(300,445),(400,451),(620,451)],586,
             [(0,392),(100,392),(230,406),(260,416),(300,434),(400,442),(540,443),(590,438),(620,428)],
             [(0,486),(620,486)],(466,24)),
       '01':([(0,470),(150,472),(200,484),(250,502),(300,508),(350,513),(400,520),(450,522),(620,522)],551,
             [(0,436),(150,450),(250,468),(280,490),(350,501),(400,506),(540,509),(620,498)],
             [(0,624),(620,624)],(250,130)),
       '07':([(0,395),(200,395),(400,412),(470,408),(510,401),(540,394),(586,381),(620,378)],586,
             [(0,378),(180,384),(250,392),(300,402),(400,407),(450,402),(515,383),(560,368),(620,362)],
             [(0,434),(530,434),(555,426),(590,424),(620,424)],(452,22))}
def side(i,g,cx):
    """g：領口在第 0 列、高 H 的正面圖"""
    rng=np.random.default_rng(int(i)+5);short=i in SHORT
    op=g[...,3]>190;half=np.array([op[y,cx:].sum() for y in range(H)],float);med=np.median(half[H//4:H*3//4])
    R=np.array([np.where(op[y])[0].max() if op[y].any() else cx for y in range(H)])
    hem=np.where(op[:,cx+int(.12*med):cx+int(.3*med)].mean(1)>.6)[0][-1]
    hem=min(hem,int(H*TRIM.get(i,1)))
    U=np.arange(H)/H
    # 袖子在照片裡的寬度：有縫隙的列直接量，其他用估的
    bw=np.full(H,np.nan)
    for y in range(int(.3*H),H):
        xs=np.where(op[y,cx:])[0]
        if len(xs)>20:
            d=np.where(np.diff(xs)>3)[0]
            if len(d) and .15*med<len(xs)-d[-1]-1<.65*med: bw[y]=len(xs)-d[-1]-1
    if short:
        yc=int(np.argmax(R[:int(.62*H)]));base=np.median(R[int(.68*H):int(.85*H)])
        low=np.where(R[yc:]<base+.35*(R[yc]-base))[0];cuff=yc+int(.08*(low[0] if len(low) else 20))
        bw[:]=np.maximum(.3*med,R-base)
        if i in TEE: cuff=int(DROPTO[i]*H)                    # 落肩短袖：照實際袖長往下垂
    else:
        cuff=min(H-4,np.where(half>.12*med)[0][-1]-3,int(H*TRIM.get(i,1)));known=~np.isnan(bw)
        bw=np.interp(np.arange(H),np.where(known)[0],bw[known]) if known.sum()>25 else np.full(H,.4*med)
        bw=np.clip(bw,.26*med,.5*med)
    bw=smooth(bw,18);inner=None
    blim=None;win=(45,50)
    if i in INNER:
        pts,cuff,*ex=INNER[i];line=lambda p:smooth(np.interp(np.arange(H),*zip(*p)),12)-(436-g.shape[1] if i=='98' else 0);win=ex[2] if ex else (125,95)
        blim=line(ex[0])+4 if ex else None;R=np.minimum(R,line(ex[1])).astype(int) if ex else R
        inner=line(pts)
    jit=lambda a:smooth(np.interp(np.arange(H),np.linspace(0,H,9),rng.normal(size=9)),22)*a*np.clip(U/.25,0,1)
    v=rng.uniform(-.012,.012)
    r=curve(U,[(0,.56),(.02,.585),(.04,.65),(.07,.745),(.1,.825),(.14,.885),(.2,.912),(.34,.93+v),(.55,.925+v),(.8,.9),(1,.885)])+jit(.009)
    l=curve(U,[(0,.315),(.03,.275),(.08,.205),(.16,.145),(.4,.10),(1,.035)])+jit(.01)
    s=curve(U,[(0,.6),(.05,.7),(.09,.66),(.16,.555),(.28,.5),(.5,.475+v),(.75,.50),(1,.555)])+jit(.012)
    if i in TEE:                                         # 袖管往袖口微微張開，衣身比袖子窄
        s=curve(U,[(0,.62),(.05,.7),(.09,.67),(.15,.575),(.22,.53),(.34,.49),(.46,.455),(1,.455)])+jit(.006)
        r=r+np.interp(U,[0,.2,.46,.47,1],[0,.004,.022,.022,.022])
    s=np.minimum(s,r-.01)
    X=np.arange(W)+.5;out=np.zeros((H+G,W,4))
    fold=noise(rng,H,W,210,17);fine=noise(rng,H,W,120,8);lean=(np.arange(H)[:,None]*.05).astype(int)
    fold=np.take_along_axis(fold,(np.arange(W)[None]+lean)%W,1)
    amp=np.clip((U-.1)/.35,0,1)
    tx=tile(g,cx,med,.24 if i in('26','59') else .5,i in TEE)   # 這兩件上下拼色，只取上半
    if i=='22':                                          # 橫條紋：肩膀直接用同一高度的條紋，和衣身接得起來
        for y in range(-G,240): tx[y+G]=row(g,y if y>=34 else 66+abs((34-y)%28-14),np.arange(350,396 if y>=62 else 374),np.arange(W)/W)
    def put(y,m,col,a):
        o=out[y+G];a=a[:,None];o[m,:3]=o[m,:3]*(1-a)+col*a;o[m,3:]=255*(a+o[m,3:]/255*(1-a))
    # 衣身
    ph=rng.uniform(0,6);end=hem-5+4.5*np.sin(X/W*10+ph)+4.5*np.sin(X/W*4+ph*2)-9*(X/W-.45)**2
    for y in range(min(H,hem+8)):
        ys=min(y,hem-4);xs=np.where(op[ys,cx:])[0]+cx
        if len(xs)<8: continue
        xs=xs[int(.45*len(xs)*np.clip((.23-U[y])/.1,0,1)):-2]        # 跳過照片裡的領子和衣架，領子另外畫
        if short:
            lim=base-4+(1-np.clip((U[y]-.06)/.12,0,1))*(R[ys]-base);xs=xs[xs<max(lim,xs[0]+9)]
        if i=='22': xs=xs[xs<np.interp(ys,[0,150,350,356],[400,402,424,999])]      # 衣身不要帶到照片裡的袖子
        if inner is not None: xs=xs[xs<(inner if blim is None else blim)[ys]-13]
        x0,x1=l[y]*W,(r[y]-(.085 if i in TEE else .018)*np.clip((U[y]-(.1 if i in TEE else 0))/(.1 if i in TEE else .2),0,1))*W;m=(X>x0-1)&(X<x1+1);q=(X[m]-x0)/(x1-x0)
        keep=1-np.clip((U[y]-.1)/.2,0,1)*bw[ys]/max(half[ys],1)*(0 if short and y>cuff else 1)
        q2=np.interp(q,[0,np.clip((s[y]*W-x0)/(x1-x0),.2,.98),1],[0,max(.3,keep),1]) if U[y]>.1 and not short and inner is None else q
        sh=np.interp(q,[0,.2,.5,.8,.95,1],[.5,.68,.86,1.02,.95,.78])
        d=s[y]*W-X[m];live=np.clip((U[y]-.07)/.1,0,1)*(np.clip((cuff+10-y)/14,0,1))
        sh=sh*(1-.42*live*np.exp(-np.clip(d,0,99)/8)*(d>-2))
        sh=sh*(1+.085*amp[y]*fold[y,m]+.02*amp[y]*fine[y,m])*(1-.2*np.clip((y-end[m]+7)/7,0,1))
        if inner is not None: sh=sh*(1-.30*(X[m]>s[y]*W-2)*np.clip((y-cuff*.9)/10,0,1))     # 袖口下方露出的衣襬在陰影裡
        late=inner is not None or i in('71','09','22');z=np.clip((y-(70 if late else 45))/(110 if late else 50),0,1);z=z*z*(3-2*z);col=row(g,ys,xs,q2)*z+tx[y+G,m]*(1-z)
        put(y,m,col*sh[:,None],np.clip(np.minimum(X[m]-x0,x1-X[m])+.5,0,1)*np.clip(end[m]-y,0,1))
    # 袖子：從肩線自然落下，前緣有陰影，袖口略往內收
    if i in TEE: tee_sleeve(i,g,tx,out,s,r,cuff)
    if i=='51':                                          # 袖子的布：取衣身平整、連續的一塊，亮度對齊袖口
        src=np.arange(262,340);gain=g[440:530,492:515,:3].mean((0,1))/g[130:460,262:340,:3].mean((0,1))
        for y in range(40,475):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(g,int(130+(y-40)*.755),src,np.clip((X[m]-x0)/(x1-x0),0,1))*gain*z
    if i=='63':                                          # 袖子上半部太窄會被拉糊：改鋪衣身平整、連續的一塊
        src=np.arange(350,438);gain=g[300:440,492:530,:3].mean((0,1))/g[105:440,350:438,:3].mean((0,1))
        for y in range(40,420):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(g,int(105+(y-40)*.88),src,np.clip((X[m]-x0)/(x1-x0),0,1))*gain*z
    if i=='17':                                          # 同上：針織衫的袖子在照片裡大半被衣身擋住，上段用衣身的織紋
        src=np.arange(315,402);a0=g[430:540,466:495,:3].mean((0,1));b0=g[105:480,315:402,:3].mean((0,1));gain=a0.mean()/b0.mean()*1.04
        g=g.copy();g[:,440:,:3]*=b0*gain/a0                # 照片裡袖子偏黃，色調對齊衣身
        for y in range(40,500):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(g,int(105+(y-40)*.8),src,np.clip((X[m]-x0)/(x1-x0),0,1))*gain*z
    if i=='23':                                          # 同上：襯衫袖子在照片裡只露出窄窄一條，用口袋下方平整的布，只留照片的袖口
        src=np.arange(264,364);a0=g[440:530,458:472,:3].mean((0,1));b0=g[328:590,264:364,:3].mean((0,1));gain=(a0.mean()/b0.mean()+1)/2
        g=g.copy();g[:,449:,:3]*=b0*gain/a0
        flat=g.copy();lum=g[300:612,240:390,:3].mean(2);soft=np.array(Image.fromarray(lum.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(5))).astype(float)
        flat[300:612,240:390,:3]*=((np.median(soft)/soft)**.75)[...,None]      # 撫平摺痕的明暗，保留布紋
        for y in range(40,500):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(flat,int(328+(y-40)*.565),src,np.clip((X[m]-x0)/(x1-x0),0,1))*gain*z
    if i=='01':                                          # 同上：袖子上段改用口袋那塊平整的布並撫平明暗，下段和袖口用照片
        src=np.arange(418,506);flat=g.copy();lum=g[395:575,395:515,:3].mean(2);soft=np.array(Image.fromarray(lum.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(5))).astype(float)
        flat[395:575,395:515,:3]*=((np.median(soft)/soft)**.75)[...,None];gain=g[380:480,535:575,:3].mean((0,1))/flat[414:560,418:506,:3].mean((0,1))
        for y in range(40,400):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(flat,int(414+(y-40)*.4),src,np.clip((X[m]-x0)/(x1-x0),0,1))*gain*z
    if i=='07':                                          # 同上：袖子在照片裡幾乎全被衣身擋住，用衣身平整的布，只留照片的袖口
        src=np.arange(241,299);flat=g.copy();lum=g[90:500,236:330,:3].mean(2);soft=np.array(Image.fromarray(lum.clip(0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(5))).astype(float)
        flat[90:500,236:330,:3]*=((np.median(soft)/soft)**.6)[...,None];a0=g[510:535,402:424,:3].mean((0,1));b0=flat[125:465,241:299,:3].mean((0,1));g=g.copy();g[500:,376:,:3]*=b0/a0
        for y in range(40,500):
            x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);z=np.clip((y-40)/60,0,1)
            tx[y+G,m]=tx[y+G,m]*(1-z)+row(flat,int(125+(y-40)*.73),src,np.clip((X[m]-x0)/(x1-x0),0,1))*z
    L=cuff if short else min(int(cuff*(1.0 if i=='01' else .94)),hem-int(rng.uniform(18,32)))
    for y in range(int(.045*H),0 if i in TEE else L+6):
        ys=min(cuff-2,int(y*(cuff/L)));xs=np.where(op[ys,cx:])[0]+cx
        if len(xs)<8: continue
        n=max(8,min(len(xs),int(bw[ys])));t=np.clip((U[y]-.1)/.2,0,1)
        n=int(n*t+(1-t)*len(xs)*np.clip((r[y]-s[y])/(r[y]-l[y]),.05,1));xs=xs[-max(8,n):-1]
        if inner is not None: xs=np.arange(int(inner[ys]+7) if blim is None else min(int(inner[ys]+7),R[ys]-17),R[ys]-5) if ys>(120 if blim is None else 70) else xs
        if i=='50' and 500<ys<533: xs=np.where(xs>493,xs-28,xs)      # 先用旁邊的布蓋掉被擠壓的 logo，最後再放上完整的
        if i=='63' and 464<ys<498: xs=np.where(xs>544,xs-42,xs)      # 同上：先蓋掉貼邊的 logo，最後再放完整的
        if inner is not None and len(xs)<8: continue
        x0,x1=s[y]*W,r[y]*W;m=(X>x0-1)&(X<x1+1);q=(X[m]-x0)/(x1-x0)
        e=L-5*(2*q-1)**2*(.6)+3*q
        c=np.clip((U[y]-.06)/.12,0,1);sh=np.interp(q,[0,.1,.28,.5,.72,.9,1],[.66,.84,1.0,1.1,1.05,.9,.7]);sh=sh*c+(1-c)*np.interp(q,[0,.6,1],[.97,1.02,.8])
        sh=sh*(1+.075*amp[y]*fold[y,m]+.025*amp[y]*fine[y,m])*(1-.25*np.clip((y-e+4)/4,0,1))
        if i=='51':                                      # 袖子皺摺太多：改鋪衣身平整的布，再加幾道柔和的直向垂墜
            w=np.clip((U[y]-.16)/.3,0,1)*np.clip((L*.94-y)/60,0,1)
            for at,wd,dp in ((.24,.10,.13),(.62,.12,.10),(.84,.07,.08)):
                d=(q-at-.05*np.sin(U[y]*5+at*9))/wd;sh=sh*(1-w*dp*np.exp(-d*d))*(1+w*dp*.5*np.exp(-(d-1.8)**2))
        a=np.clip(np.minimum((X[m]-x0)/(1+5*(1-c)),x1-X[m])+.5,0,1)*np.clip(e-y,0,1)
        z=np.clip((y-(45 if inner is None else win[0]))/(50 if inner is None else win[1]),0,1);z=z*z*(3-2*z)
        put(y,m,(row(g,ys,xs,q)*z+tx[y+G,m]*(1-z))*sh[:,None],a)
    if i=='50':                                          # 袖口 logo：從照片取出完整的一塊，照原比例放回袖子上
        b=g[500:533,490:521];rgb=b[...,:3];yel=np.clip((rgb[...,:2].min(2)-rgb[...,2]-14)/22,0,1)*(b[...,3]>200)
        yy,xx=np.where(yel>.5);y0,y1,x0,x1=yy.min()-1,yy.max()+2,xx.min()-1,xx.max()+2
        hole=np.zeros_like(yel);hole[y0+1:y1-1,x0+1:x1-1]=1                                   # logo 中間的白色 C 也要保留
        k=np.maximum(yel,hole*np.clip((yel[:,::-1].cumsum(1)[:,::-1]>.5)*1.,0,1))[y0:y1,x0:x1,None];p=rgb[y0:y1,x0:x1]
        Y=int((500+y0)*L/cuff)+G;X0=int(r[Y-G]*W)-(x1-x0)-13;o=out[Y:Y+y1-y0,X0:X0+x1-x0]
        o[...,:3]=o[...,:3]*(1-k)+p*.97*k
    if i=='63':                                          # 袖口的 C logo：從照片取出完整的一塊放回
        b=g[466:496,544:574,:3];lum=b.mean(2);bg=np.median(lum);hit=(lum<bg-45)|(lum>bg+38)
        hit&=np.array(Image.fromarray(hit.astype('uint8')*255).filter(ImageFilter.MedianFilter(3)))>0
        k=np.zeros_like(lum)
        for y in range(len(k)):
            w=np.where(hit[y])[0]
            if len(w)>3: k[y,w[0]:w[-1]+1]=1
        yy,xx=np.where(k>0);k=np.array(Image.fromarray((k*255).astype('uint8')).filter(ImageFilter.GaussianBlur(.6)))/255
        y0,y1,x0,x1=yy.min()-1,yy.max()+2,max(xx.min()-1,0),xx.max()+2;k=k[y0:y1,x0:x1,None];p=b[y0:y1,x0:x1]
        Y=int((466+y0)*L/cuff)+G;X0=int(r[Y-G]*W)-p.shape[1]-13;o=out[Y:Y+p.shape[0],X0:X0+p.shape[1]]
        o[...,:3]=o[...,:3]*(1-k)+p*.97*k
    if i=='66':                                          # 左胸的紅心會被袖子擋住：從照片取出，轉角度後放在袖子前方
        rgb=g[...,:3];red=np.clip((rgb[...,0]-rgb[...,1:].max(2)-18)/30,0,1);ink=np.clip((215-rgb.min(2))/60,0,1)
        box=(slice(int(.16*H),int(.34*H)),slice(cx+int(.3*med),cx+int(.85*med)));yy,xx=np.where(red[box]>.5)
        y0,y1=yy.min()+box[0].start-3,yy.max()+box[0].start+4;x0,x1=xx.min()+box[1].start-3,xx.max()+box[1].start+4
        p=np.dstack([rgb[y0:y1,x0:x1],ink[y0:y1,x0:x1]*255]).clip(0,255).astype('uint8');w=round((x1-x0)*.74)
        p=np.array(Image.fromarray(p).resize((w,y1-y0),Image.LANCZOS)).astype(float);X0=round(.385*W-w/2);o=out[y0+G:y1+G,X0:X0+w];k=p[...,3:]/255
        o[...,:3]=o[...,:3]*(1-k)+p[...,:3]*.95*k
    out=neck(out,tx,KIND.get(i,'crew'),rng)
    return Image.fromarray(out.clip(0,255).astype('uint8'))
def one(a):
    i,A,B=a
    a=np.array(Image.open(f'{A}/{i}.png').convert('RGBA')).astype(float);al=a[...,3];al[al<30]=0
    ys=np.where((al>120).sum(1)>3)[0];xs=np.where((al>120).sum(0)>3)[0]
    a=a[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1];op=a[...,3]>120;full=op.shape[1]
    top=np.argmax(op.sum(1)>.22*full);k=H/(len(a)-top);ay,ax=apex(op,top)
    if i in WHITE: wood(a,ay,ax,k,i in PALE)
    f=Image.fromarray(a[ay:].clip(0,255).astype('uint8'));h=max(ax,full-ax)
    c=Image.new('RGBA',(h*2,f.height));c.paste(f,(h-ax,0));c.resize((round(c.width*k),round(c.height*k)),Image.LANCZOS).save(f'{B}/f{i}.webp',quality=80,method=6)
    g=np.array(Image.fromarray(a[top:].clip(0,255).astype('uint8')).resize((round(full*k),H),Image.LANCZOS)).astype(float)
    side(i,g,round(np.where(op[top])[0].mean()*k)).save(f'{B}/s{i}.webp',quality=84,method=6)
    return i,round((top-ay)*k),round(c.width*k),round(c.height*k)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        for r in p.map(one,[(i,*sys.argv[1:3]) for i in ids]): print(*r,end=' | ')

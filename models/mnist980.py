#coding:L1
from torch.nn.functional import*
def f(X):
 a=Tensor([*map(ord,"j°fl¢§½‘q'm«pcd€¯Wh£‘t ®ŒSF±VU°Ìt±ÂŽ5nÌE€®††c¡x&UncÜ+“eD &°¬’ž‘3wvIE¡srUE¢¯q»)to»†F°ÏvdžP¨{R¯®e‚ìÝ¢b…‘ºod„­et¬°€€­®b«¢ ¯¤ƒ_ cpoŽFr“‘doqo†ÂY¾Td€Tv‚6•Û6fŸ‚p™gƒê–ec‡t‘»pC€C…³t¡fq²‚pÙeU¯8oè58’ žC ŸÌ‚)f¡ƒƒ€~ƒ„~‡~p²5ŸØÃ´£œV’Ú²q”7(DÙi±Î€¿°^Sžp]½U°“œÏ»·ƒUu7Ë¨gu‚Ÿ‚°êf9žÐh& Ëí½®½í)UÊÍW²,Ha”bŽ‘h‘Þìb¼îÄƒS´¡uNVÎ‘rŸî­6‚ë´¯ëígžsF=7¿Oƒê¼Ážd“ì‚g…WåécÎÌ¥6EF«c½)S®ë‚„îEuÄcìS»Ðê «Àç£sé'uŸž¬žQ'ÎƒºßgrG R‚VîêÐcso'ç?D…ëîz*VŸgÏ’dÀ“­Á`¾9ï)^¢ëƒIc‰c I")])-18
 a=torch.cat([a%15,a//15])-7
 x=unfold(Tensor(X.copy())[None],28,1,2).T.view(25,1,28,28)/255
 z,v,h,w,b,u,c=a.split([10,216,480,72,8,192,8])
 x=conv2d(x,w.view(8,1,3,3),b/6,1,1).relu()
 k=(u.view(8,8,3)@v.view(8,3,9)).view(8,8,3,3)/73
 for i in 0,0:
  for j in 0,0:x=(x+conv2d(x,k,c,1,1)).relu()
  x=max_pool2d(x,2)
 return int((h.view(10,48)@avg_pool2d(x,(3,4),(2,3)).mean(0).flatten()+z*15).argmax())
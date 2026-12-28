#coding:L1
from numpy import*
from scipy.ndimage import affine_transform as g
def f(X):
 A=c_[-13.5:14]
 s=.75*sum(A.T*A*X)/(1+sum(A*A*X))
 y,x=gradient(g(X*1.,[[1,0,0],[s,1,-13.5*s]],order=1))
 R=exp(-((A.T-c_[-9.5:10:3.8])/2.7)**2)
 H=R@((x+1j*y)*exp(.25j*pi*c_[:8])[:,:,None]).real.clip(0)**3@R.T
 return int(argmax(([*map(ord,"C(gÔ=j…¹Ý^ÇÖ»åw?P—Ü(oßz›É\"jcf·ÿ2wíUŠ¼*a{q‘åÀ¥°Z:—ymµ€dø|pq”|}|Ê¯F*Šúy”}\rV^¿ÊƒxÇpÓZ·3”ÏCá[1y|aÂv%'”y?€C(y‚ÊssÃqÉ^\"v¾Ê˜vù£¯—FyBz”F<Dw|Ê‚eÐîâÍgÂ¸2ÈÖvÓæ)Éy¨Ãzîu%£x”'('.zyC=z¬§g‹W¦ÜÀ+Ð_’”ÍØÐ”(ÛÁy\\€1äx2‚__‚zyzÁÛåÓys|–ÛÇöoyMx{ Ï++¥ÊÄE'C1_qyy,(z¬”iÁ|MØ®vÓÜÈÕUy¯Á>z&(]üyÇvC)2/ë]”‚doWX}jê?\"¡F~1=žKm«‹_‚1šÊœ)(Y×ÿÒ)|ÊšyP)‚½ÅÓwzß©YbÉÇÊfplmƒa(v¶‰qÁÉë¯¯\"tÛ™´\rO‚ÆÊwO1®`Bv;ñ·“C‘v^\r•‘ˆ¶‚yCÓ#xú—(}}”ÊŽsD•n”p,—y[Æyy…‚g^n‘‡©}.^yÅ«]¦ry¹^À£ÊäEB¿È”ý'Æv|”Ûv”—”‘:1|Xy}ŒŠå^y4Ð$(‚ªæéx\rNphžÔyÔ^^ÂË‚c‚d¦]^^*áByFEu«E|F}ÿTvS Ó““8˜‚`ÿ^‘zyÓƒ€zyyÅX‚ÐÈ^`YÂnqÁs^Ü“^V^UœpÓï‚|v")]//3**c_[:5]%3).reshape(10,-1)@sqrt(H/(H.sum(0)+1e-4)).flat))
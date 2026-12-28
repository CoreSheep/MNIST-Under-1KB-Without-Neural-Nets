// Pure JS port of fisher.py, compress.py and the three embedded NumPy programs.
function buildClassifier(payload) {
  const floats = n => new Float64Array(n);
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const read = s => new Float32Array(bytes(s).buffer);
  const {center, axes, mu, prob, scale, bias, w, fullBias} = Object.fromEntries(
    Object.entries(payload.floats).map(([k, v]) => [k, read(v)]));
  const variance = read(payload.floats.var);
  const power = (c, n) => Number(BigInt.asIntN(64, BigInt(c) ** BigInt(n))) / 2**63;
  const table = Array.from({length: 256}, (_, c) => [15,16,17].map(n => power(c,n)));
  const packed = new Float32Array(w.length);
  bytes(payload.codes).forEach((code, i) => {
    const c = i % 10, start = 30*Math.floor(i/10) + c;
    table[code].forEach((weight,k) => packed[start+k*10] = Math.fround(weight)*scale[c]);
  });

  function tiny(size) {
    const seeds = bytes(payload.tiny[size === 154 ? '154_v1' : '103']), cols = size === 154 ? 4 : 7;
    const left = size === 154 ? 6 : 0;
    const weights = Array.from({length: 7*cols*10}, (_,i) =>
      power(seeds[i % seeds.length], (size === 154 ? 9 : 11)+Math.floor(i/seeds.length)));
    return x => {
      const out = floats(10);
      for (let y=0; y<28; y++) for (let j=0; j<4*cols; j++) {
        const k = (Math.floor(y/4)*cols + Math.floor(j/4))*10;
        for (let c=0; c<10; c++) out[c] += x[y*28+j+left]*weights[k+c];
      }
      return out;
    };
  }
  const short = tiny(103), medium = tiny(154);

  // Evaluate the 48 selected inverse FFT coefficients directly. The last
  // frequency axis represents a real signal of length 2*(28-1) = 54.
  function spectralDigit() {
    const seeds = bytes(payload.tiny[154]);
    const kernels = Array.from({length:10}, () => floats(6*784));
    const tau=2*Math.PI;
    for (let u=0; u<3; u++) for (let v=0; v<3; v++) {
      if (!u && !v) continue;
      const base = (u*3+v-1)*6;
      for (let a=0; a<3; a++) for (let b=0; b<2; b++) {
        const co=floats(10), si=floats(10);
        for (let q=0; q<2; q++) for (let p=0; p<3; p++) {
          const phase=tau*(p*a/3+q*b/2);
          for (let c=0; c<10; c++) {
            // Negate for the shared argmax UI. The NumPy file uses argmin.
            const w=-power(seeds[base+q*3+p],11+c);
            co[c]+=w*Math.cos(phase);
            si[c]+=w*Math.sin(phase);
          }
        }
        for (let j=0; j<784; j++) {
          const phase=tau*(u*(j%28)/54+v*Math.floor(j/28)/28);
          const factor=(j%28===0 || j%28===27 ? 1 : 2)/(54*28*6);
          const re=factor*Math.cos(phase), im=factor*Math.sin(phase);
          for(let c=0; c<10; c++)
            kernels[c][(a*2+b)*784+j]+=co[c]*re-si[c]*im;
        }
      }
    }
    function derivative(x, stride) {
      const out=floats(784);
      for (let i=0; i<784; i++) {
        const pos=Math.floor(i/stride)%28;
        out[i]=pos===0 ? x[i+stride]-x[i] : pos===27 ? x[i]-x[i-stride] :
          (x[i+stride]-x[i-stride])/2;
      }
      return out;
    }
    return x=>{
      const gy=derivative(x,28), gx=derivative(x,1);
      const diff=gy.map((y,i)=>gx[i]-y);
      const maps=[diff,diff,derivative(gy,28),derivative(gx,28),
        derivative(gy,1),derivative(gx,1)];
      const response=floats(6*784);
      for (let i=0;i<6;i++) for (let j=0;j<784;j++) response[i*784+j]=maps[i][j]*x[j];
      return kernels.map(kernel=>{
        let sum=0;
        for(let i=0;i<response.length;i++) sum+=response[i]*kernel[i];
        return sum;
      });
    };
  }
  const spectral=spectralDigit();

  function deskew(x) {
    let cross=0, square=1;
    for (let k=0; k<x.length; k++) {
      const i = Math.floor(k/28)-13.5;
      cross += x[k]*i*(k%28-13.5);
      square += x[k]*i*i;
    }
    const slope = Math.fround(.8*Math.fround(cross/square)), out = new Uint8Array(784);
    for (let y=0; y<28; y++) for (let j=0; j<28; j++) {
      const src = Math.fround(j+Math.fround(slope*(y-13.5)));
      if (src<0 || src>27) continue;
      const i = Math.floor(src), k = y*28+i;
      out[y*28+j] = Math.round(x[k]+(src-i)*((x[k+1]||0)-x[k]));
    }
    return out;
  }

  const tent = Array.from({length:12}, (_,k) =>
    Array.from({length:28}, (_,j) => Math.max(0,1-Math.abs(2.5+2*k-j)/4)));
  function project(x) {
    const edges = floats(28*28*8), tmp = floats(12*28*8), hist = floats(12*12*8);
    for (let y=0; y<28; y++) for (let j=0; j<28; j++) {
      const k = y*28+j;
      const gx = j && j<27 ? (x[k+1]-x[k-1])/255 : 0;
      const gy = y && y<27 ? (x[k+28]-x[k-28])/255 : 0;
      const d = (gx+gy)*Math.SQRT1_2, e = (gy-gx)*Math.SQRT1_2;
      edges.set([gx,d,gy,e,-gx,-d,-gy,-e],k*8);
    }
    for (let i=0; i<12; i++) for (let y=0; y<28; y++) {
      const t = tent[i][y];
      if (!t) continue;
      for (let k=0; k<28*8; k++) tmp[i*224+k] += t*Math.max(0,edges[y*224+k]);
    }
    for (let i=0; i<12; i++) for (let j=0; j<12; j++) {
      for (let x=0; x<28; x++) {
        const t = tent[j][x];
        if (!t) continue;
        for (let k=0; k<8; k++) hist[(i*12+j)*8+k] += t*tmp[(i*28+x)*8+k];
      }
    }
    const z = floats(64*24), p = floats(72);
    for (let i=0; i<8; i++) for (let j=0; j<8; j++) {
      const row=(i*8+j)*24;
      let s=.5, pos=0;
      for (let k=0; k<8; k++) for (let a=0; a<5; a+=2) for (let b=0; b<5; b+=2) {
        p[pos] = hist[((i+a)*12+j+b)*8+k];
        s += p[pos++];
      }
      for (let k=0; k<72; k++) {
        const v = Math.sqrt(p[k]/s)-center[k];
        for (let d=0; d<22; d++) z[row+d] += v*axes[k*22+d];
      }
      z[row+22] = -1.6+j*3.2/7;
      z[row+23] = -1.6+i*3.2/7;
    }
    return z;
  }

  function normalize(v) {
    let s=0;
    for (const x of v) s += x*x;
    const factor = 1/Math.max(1e-8, Math.sqrt(s));
    for (let i=0; i<v.length; i++) v[i] *= factor;
    return v;
  }
  const inv = Float64Array.from(variance, x => 1/Math.sqrt(x));
  const prior = Float64Array.from(prob, Math.log);
  for (let k=0; k<inv.length; k++) prior[Math.floor(k/24)] += Math.log(inv[k]);
  function encode(x) {
    const z = project(x), fv = floats(6144), q = floats(128), diff = floats(128*24);
    for (let i=0; i<64; i++) {
      let max=-Infinity, sum=0;
      for (let k=0; k<128; k++) {
        let s=0;
        for (let d=0; d<24; d++) {
          const j=k*24+d;
          const val = (z[i*24+d]-mu[j])*inv[j];
          diff[j] = val;
          s += val*val;
        }
        q[k] = prior[k]-.5*s;
        max = Math.max(max,q[k]);
      }
      for (let k=0; k<128; k++) sum += q[k] = Math.exp(q[k]-max);
      for (let k=0; k<128; k++) {
        const r = q[k]/(sum*Math.sqrt(prob[k]));
        for (let d=0; d<24; d++) {
          const val=diff[k*24+d];
          fv[k*48+d] += r*val;
          fv[k*48+d+24] += r*(val*val-1)*Math.SQRT1_2;
        }
      }
    }
    for (let k=0; k<fv.length; k++) fv[k] = Math.sign(fv[k])*Math.sqrt(Math.abs(fv[k]));
    return normalize(fv);
  }

  return x => {
    const a=encode(x), b=encode(deskew(x));
    for (let i=0; i<a.length; i++) a[i]+=b[i];
    normalize(a);
    const large=Float64Array.from(fullBias), small=Float64Array.from(bias);
    for (let i=0; i<a.length; i++) for (let k=0; k<10; k++) {
      large[k]+=a[i]*w[i*10+k];
      small[k]+=a[i]*packed[i*10+k];
    }
    return {packed:small, fisher:large, tiny154:spectral(x), tiny154_v1:medium(x), tiny103:short(x)};
  };
}

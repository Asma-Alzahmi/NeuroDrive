// Dense neural network, ReLU hidden layers, linear Q outputs.
class DQN {
 constructor(){this.layers=[[7,24],[24,16],[16,3]].map(([n,m])=>({w:Array.from({length:m},()=>Array.from({length:n},()=> (Math.random()*2-1)*Math.sqrt(6/n))),b:Array(m).fill(0)}));this.sync();this.updates=0;this.loss=0;}
 sync(){this.target=JSON.parse(JSON.stringify(this.layers));}
 forward(s,layers=this.layers){const f=[s];layers.forEach((l,i)=>{f.push(l.w.map((w,j)=>{const z=w.reduce((a,v,k)=>a+v*f[i][k],l.b[j]);return i===2?z:Math.max(0,z)}))});return f;}
 train(memory,lr){if(memory.length<256)return;let loss=0;for(let k=0;k<16;k++){const e=memory[Math.floor(Math.random()*memory.length)],f=this.forward(e.s),y=e.r+(e.done?0:.98*Math.max(...this.forward(e.ns,this.target)[3])),err=f[3][e.a]-y;loss+=err*err;let d=[0,0,0];d[e.a]=Math.max(-1,Math.min(1,err));for(let i=2;i>=0;i--){const l=this.layers[i],p=f[i],nd=p.map((v,j)=>l.w.reduce((a,w,k)=>a+w[j]*d[k],0)*(i===0||v>0?1:0));l.w.forEach((w,j)=>{w.forEach((v,t)=>w[t]-=lr*d[j]*p[t]);l.b[j]-=lr*d[j]});d=nd;}}this.loss=.95*this.loss+.05*loss/16;if(++this.updates%200===0)this.sync();}
}

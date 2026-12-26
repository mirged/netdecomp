// Runs the page's own script against a stub DOM and checks the live program on every input.
const s=require('fs').readFileSync('index.html','utf8').match(/<script>([\s\S]*)<\/script>/)[1],els={};
const el=i=>els[i]??={value:{a:17,b:50,d:0,x:12,y:41}[i],setAttribute(){},addEventListener(t,f){this.f=f},clientWidth:340};
globalThis.document={getElementById:el};globalThis.ResizeObserver=class{observe(){}};
eval(s);console.log(els.say.textContent);
let ok=0,bad=0,fam=0;for(let a=0;a<59;a++)for(let b=0;b<59;b++)ok+=run('add',a,b,0).ans==(a+b)%59;
for(let a=1;a<59;a++)for(let b=1;b<59;b++)if(run('mul',a,b,0).ans!=a*b%59){bad++;fam+=a+b==59}
console.log('add right',ok,'of 3481; mul wrong',bad,'with a+b=59:',fam);
els.mul.onclick();els.a.value=7;els.b.value=52;els.a.f();console.log(els.say.textContent);
els.d.value=95;els.d.f();console.log(els.say.textContent,/NaN|undefined/.test(els.ring.innerHTML+els.learn.innerHTML));
const TB=JSON.parse(s.match(/const D=(.*?),\$=/)[1]).shuf.table;let g=0;for(let a=0;a<60;a++)for(let b=0;b<60;b++)g+=mix(a,b).c==TB[a][b];console.log('shuffles right',g,'of 3600',els.tell.textContent);

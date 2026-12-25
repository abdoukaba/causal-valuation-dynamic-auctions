/* Run with Node 18 or later from the replication directory after build_explorer.py.
   The HTML is a local trusted simulation distributed with this script. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2] || 'Gibbs_Auction_Explorer.html','utf8');
const code = html.split('<script>')[1].split('</script>')[0];
const elements = new Map();
class Control {
  constructor(){this.style={};this.nodes=[];this.lastChild={};this.clientWidth=800;this.offsetWidth=100}
  querySelector(){return this}
  setAttribute(name,val){this[name]=val}
  addEventListener(name,fn){this[name]=fn}
  replaceChildren(){this.nodes=[]}
  appendChild(x){this.nodes.push(x)}
}
const document={
  createElement:()=>new Control(),
  createElementNS:()=>new Control(),
  getElementById(id){if(!elements.has(id))elements.set(id,new Control());return elements.get(id)}
};
for(const [id,value] of Object.entries({case:'base',rule:'first',t:1,p:20,b:16,design:0}))document.getElementById(id).value=value;
const test = [
 'let count=0;',
 'for(const name of ["base","anchor","brief","high"])for(const rule of ["first","second"]){',
 ' $("case").value=name; $("rule").value=rule;',
 ' for(let t=1;t<=24;t++)for(let b=0;b<=16;b++)for(let i=0;i<=40;i++){',
 '   $("t").value=t;$("b").value=b;$("p").value=i;',
 '   selected=8;',
 '   const {pi,marks}=render();',
 '   assert.equal(pi.length,Math.min(8,b)+1);',
 '   assert.ok(Math.abs(pi.reduce((a,b)=>a+b,0)-1)<1e-10);',
 '   assert.ok(pi.every(x=>x>=0 && x<=1));',
 '   for(let a=0;a<pi.length;a++){',
 '     assert.ok(Math.abs(marks[a].reduce((x,m)=>x+m.prob,0)-1)<1e-10);',
 '     assert.ok(Math.abs(marks[a].reduce((x,m)=>x+m.prob*m.posterior,0)-i/40)<1e-10);',
 '     assert.ok(marks[a].every(m=>m.cost>=0 && m.cost<=a && m.after==b-m.cost && m.after>=0 && m.posterior>=0 && m.posterior<=1));',
 '   }',
 '   assert.ok(selected<=b);count++;',
 ' }',
 '}',
 '$("reset").onclick(); assert.equal($("profit").textContent,"0.051319");',
 'assert.equal($("win").textContent,"Win probability 50.94%");',
 '$("rule").value="second";$("rule").input();assert.equal($("win").textContent,"Win probability 44.01%");',
 'assert.equal(designs.length,16);for(const d of designs)for(const r of [d.first,d.second]){assert.ok(Math.abs(r.off-(1-r.pr/r.pp))<1e-12);assert.ok(r.pr>0&&r.pr<r.pp);}',
 'assert.ok(Math.abs(designs[0].first.off-0.5119021844)<1e-9&&Math.abs(designs[0].second.off-0.2196)<1e-3);',
 'console.log("Passed normalization, budget and posterior checks at",count,"grid states across eight scenarios.");'
].join('\n');
vm.runInNewContext(code+'\n'+test,{document,console,assert,atob,addEventListener(){},innerWidth:1200});

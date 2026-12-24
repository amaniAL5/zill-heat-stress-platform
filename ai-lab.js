/* ZILL AI — ظِل الذكي: نموذج تعلّم آلي يعمل داخل المتصفح + مخطط ساعات ذكي + مساعد أسئلة.
   لا يرسل أي بيانات إلى خادم. المعادلة ZILL-HSI-1 تبقى المرجع الرسمي للقرار. */
(function(){
'use strict';
const KEY='zill_ai_v1';
const CL=['safe','mid','high','critical'];
const CN={safe:'منخفض',mid:'متوسط',high:'مرتفع',critical:'حرج'};
const CC={safe:'#258c68',mid:'#daa43d',high:'#da5a49',critical:'#9f3245'};
const $=s=>document.querySelector(s);
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const E=()=>window.ZILL_HEAT_ENGINE;

/* ---------- ميزات النموذج ---------- */
function feats(v){ // v: {temp,humidity,duration,exposure,shade}
  const hi=E().heatIndexC(v.temp,v.humidity);
  const open=v.exposure==='open'?1:0;
  const sh=v.shade==='none'?1:v.shade==='partial'?.5:0;
  return [clamp((hi-25)/30,0,1),clamp(v.duration/240,0,1),open,open*sh,clamp(v.humidity/100,0,1)];
}
function engineClass(v){const r=E().evaluate({tempC:v.temp,humidity:v.humidity,exposureMinutes:v.duration,sunExposure:v.exposure,shade:v.shade});
  if(!r.available)return null;return {cls:CL.indexOf(r.band),score:r.score,r}}

/* ---------- شبكة عصبية صغيرة 5→14→10→4 ---------- */
const SZ=[5,14,10,4];
let rngS=12345;const rnd=()=>{rngS=(rngS*1664525+1013904223)%4294967296;return rngS/4294967296};
const gauss=()=>Math.sqrt(-2*Math.log(rnd()+1e-9))*Math.cos(2*Math.PI*rnd());
function initNet(){const W=[],B=[];for(let l=0;l<SZ.length-1;l++){const a=SZ[l],b=SZ[l+1];W.push(Array.from({length:b},()=>Array.from({length:a},()=>gauss()*Math.sqrt(2/a))));B.push(new Array(b).fill(0))}return {W,B}}
function fwd(net,x){const acts=[x];let a=x;for(let l=0;l<net.W.length;l++){const z=net.W[l].map((w,j)=>w.reduce((s,wi,i)=>s+wi*a[i],net.B[l][j]));
  if(l<net.W.length-1)a=z.map(Math.tanh);else{const m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e.reduce((p,c)=>p+c,0);a=e.map(v=>v/s)}acts.push(a)}return acts}
const predict=(net,x)=>fwd(net,x).pop();
function trainEpoch(net,data,lr,st){ // Adam صغير، دفعات 32
  const idx=data.map((_,i)=>i);for(let i=idx.length-1;i>0;i--){const j=Math.floor(rnd()*(i+1));[idx[i],idx[j]]=[idx[j],idx[i]]}
  let loss=0;
  for(let s=0;s<idx.length;s+=32){
    const batch=idx.slice(s,s+32),gW=net.W.map(m=>m.map(r=>r.map(()=>0))),gB=net.B.map(r=>r.map(()=>0));
    for(const k of batch){const d=data[k],acts=fwd(net,d.x),out=acts[acts.length-1];loss+=-Math.log(out[d.y]+1e-9)*d.w;
      let delta=out.map((p,i)=>(p-(i===d.y?1:0))*d.w);
      for(let l=net.W.length-1;l>=0;l--){const a=acts[l];
        for(let j=0;j<delta.length;j++){gB[l][j]+=delta[j];for(let i=0;i<a.length;i++)gW[l][j][i]+=delta[j]*a[i]}
        if(l>0){const prev=acts[l];const nd=new Array(a.length).fill(0);for(let i=0;i<a.length;i++){let s2=0;for(let j=0;j<delta.length;j++)s2+=net.W[l][j][i]*delta[j];nd[i]=s2*(1-prev[i]*prev[i])}delta=nd}}}
    st.t++;const b1=.9,b2=.999,n=batch.length;
    for(let l=0;l<net.W.length;l++){
      for(let j=0;j<net.W[l].length;j++){
        for(let i=0;i<net.W[l][j].length;i++){const g=gW[l][j][i]/n,m=st.mW[l][j][i]=b1*st.mW[l][j][i]+(1-b1)*g,v=st.vW[l][j][i]=b2*st.vW[l][j][i]+(1-b2)*g*g;
          net.W[l][j][i]-=lr*(m/(1-Math.pow(b1,st.t)))/(Math.sqrt(v/(1-Math.pow(b2,st.t)))+1e-8)}
        const g=gB[l][j]/n,m=st.mB[l][j]=b1*st.mB[l][j]+(1-b1)*g,v=st.vB[l][j]=b2*st.vB[l][j]+(1-b2)*g*g;
        net.B[l][j]-=lr*(m/(1-Math.pow(b1,st.t)))/(Math.sqrt(v/(1-Math.pow(b2,st.t)))+1e-8)}}}
  return loss/data.reduce((s,d)=>s+d.w,0)}
const newState=net=>({t:0,mW:net.W.map(m=>m.map(r=>r.map(()=>0))),vW:net.W.map(m=>m.map(r=>r.map(()=>0))),mB:net.B.map(r=>r.map(()=>0)),vB:net.B.map(r=>r.map(()=>0))});

/* ---------- حالة محفوظة ---------- */
let S=load();
function load(){try{const o=JSON.parse(localStorage.getItem(KEY));if(o&&o.net&&Array.isArray(o.examples))return o}catch(e){}return {net:initNet(),examples:[],epochs:0,loss:[],trainedAt:null}}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}

function synth(n,seed){rngS=seed;const out=[];
  for(let i=0;i<n;i++){const v={temp:24+rnd()*28,humidity:10+rnd()*88,duration:Math.round(rnd()*360),exposure:rnd()<.7?'open':'covered',shade:['none','partial','full'][Math.floor(rnd()*3)]};
    const e=engineClass(v);if(e)out.push({v,x:feats(v),y:e.cls,w:1})}return out}
const TEST=()=>synth(400,777);
function dataset(){const d=synth(1600,2026);S.examples.forEach(e=>{for(let k=0;k<6;k++)d.push({v:e.v,x:feats(e.v),y:e.y,w:1})});return d}
function accuracy(set){let ok=0;const cm=[0,1,2,3].map(()=>[0,0,0,0]);set.forEach(d=>{const p=predict(S.net,d.x);const k=p.indexOf(Math.max(...p));if(k===d.y)ok++;cm[d.y][k]++});return {acc:set.length?ok/set.length:0,cm}}

/* ---------- واجهة ---------- */
const CSS=`
.zai-grid{display:grid;grid-template-columns:1fr 1fr;gap:19px;margin-bottom:20px}
.zai-tabs{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 18px}
.zai-tab{border:1px solid #dce6dc;background:#fff;color:#2a5444;border-radius:100px;padding:9px 18px;font-weight:800}
.zai-tab.on{background:#16765d;color:#fff;border-color:#16765d}
.zai-pane{display:none}.zai-pane.on{display:block}
.zai-badge{display:inline-block;background:#e6f3ec;color:#16765d;border-radius:100px;padding:4px 11px;font-size:10px;font-weight:800;margin-inline-end:6px}
.zai-prob{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:11px}
.zai-prob b{width:54px}.zai-prob i{flex:1;height:12px;border-radius:7px;background:#eef2ee;overflow:hidden;display:block}
.zai-prob i u{display:block;height:100%;border-radius:7px;transition:width .35s}
.zai-prob span{width:44px;text-align:left;font-weight:800}
.zai-cm td,.zai-cm th{text-align:center;padding:7px 9px;font-size:11px}
.zai-hours{display:grid;grid-template-columns:repeat(12,1fr);gap:7px}
.zai-h{border-radius:11px;padding:8px 3px;text-align:center;color:#fff;font-size:10px;line-height:1.7;position:relative}
.zai-h b{display:block;font-size:12px}
.zai-h.ban{background:repeating-linear-gradient(45deg,#6b7280,#6b7280 6px,#4b5563 6px,#4b5563 12px)!important}
.zai-win{border:1px solid #cfe5d6;background:#f1f9f4;border-radius:14px;padding:13px 16px;margin:9px 0;line-height:1.9}
.zai-chat{height:380px;overflow:auto;background:#f8faf7;border:1px solid #e4eae5;border-radius:14px;padding:14px;display:flex;flex-direction:column;gap:10px}
.zai-m{max-width:86%;padding:10px 14px;border-radius:14px;line-height:1.9;font-size:12px;white-space:pre-wrap}
.zai-m.u{align-self:flex-start;background:#16765d;color:#fff;border-end-start-radius:4px}
.zai-m.a{align-self:flex-end;background:#fff;border:1px solid #e0e8e1;border-end-end-radius:4px}
.zai-chips{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}
.zai-chip{border:1px solid #cfe0d5;background:#fff;border-radius:100px;padding:7px 13px;font-size:11px;color:#2b5a49}
.zai-in{display:flex;gap:9px}.zai-in input{flex:1;border:1px solid #dce6dc;border-radius:10px;padding:11px 12px;background:#fbfcfb}
.zai-canvas{width:100%;height:150px;background:#fbfcfb;border:1px solid #e4eae5;border-radius:12px}
.zai-ex{display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid #edf0ed;padding:8px 2px;font-size:11px}
@media(max-width:900px){.zai-grid{grid-template-columns:1fr}.zai-hours{grid-template-columns:repeat(6,1fr)}}
`;
const HTML=`
<div class="hero" style="min-height:150px"><div><span class="zai-badge" style="background:#ffffff22;color:#fff">ذكاء اصطناعي يعمل على جهازك</span><h2>ظِل الذكي</h2>
<p>نموذج تعلّم آلي تستطيع تدريبه وتصحيحه بنفسك، ومخطط ذكي يقترح أنسب ساعات العمل من توقعات الطقس، ومساعد يجيب عن أسئلة السلامة الحرارية. كل شيء يعمل داخل المتصفح ولا تُرسل بياناتك إلى أي خادم.</p></div><div class="sun">✦</div></div>
<div class="note" style="margin-top:16px">القرار الرسمي في المنصة يبقى للمعادلة ZILL-HSI-1 ولمسؤول السلامة. نموذج الذكاء الاصطناعي هنا أداة مساندة تُعرض بجانبها للمقارنة، وتتحسن بتصحيحات المشرف.</div>
<div class="zai-tabs"><button class="zai-tab on" data-t="plan">⏱ مخطط الساعات الذكي</button><button class="zai-tab" data-t="chat">💬 اسأل ظِل</button><button class="zai-tab" data-t="lab" data-m="1">🧪 مختبر التدريب</button></div>

<div class="zai-pane on" id="zai-plan"><div class="panel"><div class="panel-head"><div><h3>أفضل وقت للعمل اليوم</h3><small>يقرأ توقعات الحرارة والرطوبة لـ 24 ساعة، ويقيّم كل ساعة بالمعادلة وبالنموذج، ثم يقترح النوافذ الأقل خطرًا.</small></div></div>
<div class="formgrid"><div class="field"><label>مدة المهمة (دقيقة)</label><input id="zp-dur" type="number" min="15" max="480" value="120"></div>
<div class="field"><label>بيئة العمل</label><select id="zp-env"><option value="open|none">مكشوفة بلا تظليل</option><option value="open|partial">مكشوفة بتظليل جزئي</option><option value="covered|full">مظللة بالكامل</option></select></div></div>
<div class="actions" style="margin:14px 0"><button class="btn" id="zp-go">حلّل ساعات اليوم</button></div>
<div id="zp-out" class="mini">اضغط «حلّل ساعات اليوم» لجلب التوقعات.</div></div></div>

<div class="zai-pane" id="zai-chat"><div class="panel"><div class="panel-head"><div><h3>اسأل ظِل</h3><small>مساعد معرفي يجيب من قاعدة معرفة المنصة وبياناتك الحالية، وليس نموذج لغة توليدي.</small></div></div>
<div class="zai-chat" id="zc-log"></div><div class="zai-chips" id="zc-chips"></div>
<div class="zai-in"><input id="zc-in" placeholder="اكتب سؤالك… مثال: ماذا أفعل إذا شعرت بدوخة؟"><button class="btn" id="zc-send">إرسال</button></div></div></div>

<div class="zai-pane" id="zai-lab"><div class="zai-grid">
<div class="panel"><div class="panel-head"><div><h3>تدريب النموذج</h3><small>شبكة عصبية 5←14←10←4 تتعلم تصنيف مستوى الخطر.</small></div></div>
<div class="field"><label>عدد الدورات التدريبية: <span class="rangeval" id="zl-epv">40</span></label><input id="zl-ep" type="range" min="10" max="200" step="10" value="40"></div>
<div class="actions" style="margin:12px 0"><button class="btn" id="zl-train">درّب النموذج</button><button class="btn ghost" id="zl-reset">إعادة ضبط</button></div>
<canvas class="zai-canvas" id="zl-cv" width="600" height="150"></canvas>
<div id="zl-stat" class="mini" style="margin-top:10px;line-height:2"></div></div>
<div class="panel"><div class="panel-head"><div><h3>جرّب النموذج</h3><small>قارن حكم النموذج بحكم المعادلة.</small></div></div>
<div class="formgrid"><div class="field"><label>الحرارة °م</label><input id="zt-t" type="number" value="42"></div><div class="field"><label>الرطوبة %</label><input id="zt-h" type="number" value="45"></div>
<div class="field"><label>مدة التعرض (دقيقة)</label><input id="zt-d" type="number" value="120"></div><div class="field"><label>الشمس والتظليل</label><select id="zt-e"><option value="open|none">مكشوف بلا تظليل</option><option value="open|partial">مكشوف بتظليل جزئي</option><option value="covered|full">مغطى</option></select></div></div>
<div class="actions" style="margin:12px 0"><button class="btn" id="zt-go">قارن</button></div><div id="zt-out"></div></div></div>
<div class="zai-grid"><div class="panel"><div class="panel-head"><div><h3>صحّح تصنيف النموذج</h3><small>أضف حالة بحكمك المهني، وسيتعلم منها عند التدريب القادم.</small></div></div>
<div class="formgrid"><div class="field"><label>الحرارة °م</label><input id="ze-t" type="number" value="38"></div><div class="field"><label>الرطوبة %</label><input id="ze-h" type="number" value="60"></div>
<div class="field"><label>مدة التعرض (دقيقة)</label><input id="ze-d" type="number" value="90"></div><div class="field"><label>الشمس والتظليل</label><select id="ze-e"><option value="open|none">مكشوف بلا تظليل</option><option value="open|partial">مكشوف بتظليل جزئي</option><option value="covered|full">مغطى</option></select></div>
<div class="field wide"><label>حكمك على المستوى</label><select id="ze-l"><option value="0">منخفض</option><option value="1">متوسط</option><option value="2" selected>مرتفع</option><option value="3">حرج</option></select></div></div>
<div class="actions" style="margin-top:14px"><button class="btn" id="ze-add">أضف الحالة</button></div></div>
<div class="panel"><div class="panel-head"><div><h3>حالاتك المضافة <span id="ze-n"></span></h3></div></div><div id="ze-list"></div></div></div>
<div class="panel"><div class="panel-head"><div><h3>مصفوفة الالتباس</h3><small>الصفوف حكم المعادلة، والأعمدة توقع النموذج، على 400 حالة اختبار لم يتدرب عليها.</small></div></div><div class="tablewrap" id="zl-cm"></div></div>
</div>
<div class="footer">ظِل الذكي نموذج تجريبي لأغراض العرض والتعلم، ولا يُعد أداة معتمدة لقرارات السلامة المهنية.</div>`;

/* ---------- مخطط الساعات ---------- */
const sunBanNow=d=>{const m=d.getMonth()+1,day=d.getDate();const inSeason=(m>6&&m<9)||(m===6&&day>=15)||(m===9&&day<=15);return inSeason&&d.getHours()>=12&&d.getHours()<15};
function classNow(v){const e=engineClass(v);if(!e)return null;const p=predict(S.net,feats(v));const k=p.indexOf(Math.max(...p));return {eng:e.cls,ai:k,score:e.score,p}}
async function plan(){
  const out=$('#zp-out');out.innerHTML='<span class="mini">جارٍ جلب التوقعات…</span>';
  const dur=clamp(Number($('#zp-dur').value)||120,15,480);const [exposure,shade]=$('#zp-env').value.split('|');
  let j;try{const r=await fetch('https://api.open-meteo.com/v1/forecast?latitude=26.33&longitude=43.97&hourly=temperature_2m,relative_humidity_2m&timezone=Asia%2FRiyadh&forecast_days=2');if(!r.ok)throw 0;j=await r.json()}catch(e){out.innerHTML='<div class="note">تعذر جلب توقعات الطقس الآن. تحقق من الاتصال ثم أعد المحاولة.</div>';return}
  const now=new Date(),T=j.hourly.time,rows=[];
  for(let i=0;i<T.length&&rows.length<24;i++){const d=new Date(T[i]);if(d<new Date(now.getFullYear(),now.getMonth(),now.getDate(),now.getHours()))continue;
    const v={temp:j.hourly.temperature_2m[i],humidity:j.hourly.relative_humidity_2m[i],duration:dur,exposure,shade};const c=classNow(v);if(!c)continue;rows.push({d,v,c,ban:exposure==='open'&&sunBanNow(d)})}
  if(!rows.length){out.innerHTML='<div class="note">لا توجد بيانات كافية.</div>';return}
  const worst=r=>r.ban?9:Math.max(r.c.eng,r.c.ai);
  let h='<div class="zai-hours">'+rows.map(r=>{const k=r.ban?null:CL[worst(r)];return `<div class="zai-h ${r.ban?'ban':''}" style="${r.ban?'':'background:'+CC[k]}"><b>${String(r.d.getHours()).padStart(2,'0')}:00</b>${Math.round(r.v.temp)}°<br>${r.ban?'حظر':CN[k]}</div>`}).join('')+'</div>';
  h+='<div class="mini" style="margin:10px 0">لون كل ساعة هو الأعلى خطرًا بين حكم المعادلة وحكم النموذج. الساعات المخططة رمادية هي فترة حظر العمل تحت الشمس حسب القرار النظامي عند العمل المكشوف.</div>';
  const need=Math.max(1,Math.ceil(dur/60));let best=[];
  for(let s=0;s+need<=rows.length;s++){const w=rows.slice(s,s+need);if(w.some(x=>x.ban))continue;const mx=Math.max(...w.map(worst)),avg=w.reduce((a,x)=>a+x.c.score,0)/w.length;best.push({s,w,mx,avg})}
  best.sort((a,b)=>a.mx-b.mx||a.avg-b.avg);
  if(best.length){h+='<h3 style="margin:16px 0 8px;font-size:14px">النوافذ المقترحة</h3>';best.slice(0,3).forEach((b,i)=>{const a=b.w[0].d,z=new Date(b.w[b.w.length-1].d.getTime()+3600e3);const f=d=>String(d.getHours()).padStart(2,'0')+':00';
    h+=`<div class="zai-win"><b>${i+1}. من ${f(a)} إلى ${f(z)}</b> — أعلى مستوى متوقع: <span class="riskpill ${CL[b.mx]}">${CN[CL[b.mx]]}</span> · متوسط درجة الفرز ${Math.round(b.avg)}/100</div>`});
    if(best[0].mx>=2)h+='<div class="note">حتى أفضل نافذة متاحة مرتفعة الخطر. يُنصح بتأجيل المهمة أو تقسيمها إلى فترات أقصر مع راحة وتظليل وماء، ومراجعة مسؤول السلامة.</div>'}
  else h+='<div class="note">لا توجد نافذة متصلة بهذه المدة خارج فترة الحظر. قسّم المهمة إلى مراحل أقصر.</div>';
  out.innerHTML=h}

/* ---------- المساعد ---------- */
const norm=s=>String(s).replace(/[\u064B-\u0652\u0640]/g,'').replace(/[إأآ]/g,'ا').replace(/ى/g,'ي').replace(/ة/g,'ه').toLowerCase();
const KB=[
 {k:['دوخه','دوار','اغماء','اغمي','غثيان','صداع','تعب','اعراض','ضربه شمس','اجهاد حراري','تشنج','تعرق','حراره جسم'],
  a:()=>'إذا ظهرت أعراض مثل الدوخة أو الغثيان أو الصداع أو التشنج:\n١) أوقف العمل فورًا وانتقل إلى مكان مظلل أو مبرّد.\n٢) اشرب ماءً باردًا على دفعات صغيرة وأرخِ الملابس.\n٣) بلّل الجسم بماء بارد أو مروحة.\n٤) أبلغ المشرف.\nوإذا ظهر ارتباك أو إغماء أو توقف عن التعرق أو حرارة جسم شديدة فاتصل بالإسعاف 997 فورًا، فقد تكون ضربة شمس وهي حالة طارئة.'},
 {k:['997','اسعاف','طوارئ','نجده'],a:()=>'في حالة طارئة اتصل بالإسعاف 997. زر «طلب المساعدة» في المنصة يفتح مكالمة 997 مباشرة، لكنه لا يرسل بلاغًا تلقائيًا إلى المشرف، فأبلغ المشرف أو زميلًا بنفسك.'},
 {k:['ماء','شرب','سوائل','عطش','ترطيب'],a:()=>'اشرب الماء بانتظام قبل أن تعطش، على دفعات صغيرة، خصوصًا مع الجهد العالي. في الحر الشديد قد تلزم سوائل تحتوي أملاحًا حسب تعليمات مسؤول السلامة. ولا تنتظر ظهور العطش.'},
 {k:['راحه','استراحه','ظل','تظليل','تبريد'],a:()=>'الاستراحة في مكان مظلل أو مبرّد تقلل المدة الفعلية للتعرض في حساب المنصة، والتظليل يخفض نقاط خطر الشمس. كلما ارتفع المستوى زادت الحاجة لفترات راحة أكثر وأطول.'},
 {k:['حظر','12','ظهر','ظهيره','قرار','وزاره','تعميم'],a:()=>'قرار حظر العمل تحت أشعة الشمس يسري من 15 يونيو إلى 15 سبتمبر من الساعة 12 ظهرًا إلى 3 عصرًا. صفحة «حظر الشمس والتعاميم» تفحص تعارض ورديات العمال معه، ويمكن الإبلاغ عن المخالفات عبر الرقم 19911.'},
 {k:['درجه','نقاط','مؤشر','كيف تحسب','معادله','ZILL','hsi'],a:()=>'درجة الفرز من 100 تُحسب من أربعة عوامل: الحرارة المحسوسة (حتى 60 نقطة)، ومدة التعرض بعد الاستراحات (حتى 20)، والتعرض للشمس (12)، وعدم التظليل (حتى 8). المستويات: أقل من 40 منخفض، 40 إلى 69 متوسط، 70 إلى 89 مرتفع، 90 فأكثر حرج. وهي مؤشر تجريبي للفرز وليست حدًّا مهنيًا معتمدًا.'},
 {k:['منخفض','متوسط','مرتفع','حرج','ماذا افعل','وش اسوي','توصيه'],a:()=>'حسب المستوى:\nمنخفض: استمر بخطة الوقاية وراقب الأعراض.\nمتوسط: عزّز الراحة والتبريد والماء.\nمرتفع: أوقف التعرض المباشر مؤقتًا وانتقل إلى مكان مظلل أو مبرّد.\nحرج: أوقف التعرض واطلب تقييم مسؤول السلامة، وعند أي أعراض خطرة اتصل بـ 997.'},
 {k:['تقييمي','حالتي','نتيجتي','اخر تقييم','لماذا','ليش'],a:()=>{const l=window.__zillLatest||null;try{const h=(typeof data!=='undefined'&&data.history&&data.history.length)?data.history[0]||data.history[data.history.length-1]:null;if(h&&h.score!=null){const b=h.score>=90?'حرج':h.score>=70?'مرتفع':h.score>=40?'متوسط':'منخفض';return `آخر تقييم محفوظ: ${h.score}/100 (${b}). لتفسير تفصيلي لأثر كل عامل افتح صفحة «تفسير القرارات» أو «تقييم المخاطر».`}}catch(e){}return 'لا يوجد تقييم محفوظ بعد. أجرِ تقييمًا من صفحة «تقييم المخاطر» ثم اسألني مرة أخرى.'}},
 {k:['نبض','ساعه','حساس','بلوتوث','جهد'],a:()=>'يمكن ربط حساس نبض عبر البلوتوث لعرض «جهدي اليوم»، وهو مؤشر مستقل عن درجة الفرز. بياناته تبقى على هاتفك ولا تُستخدم لتقييم أدائك، والربط اختياري.'},
 {k:['خصوصيه','بيانات','خادم','يشوف','يرسل'],a:()=>'بياناتك تُحفظ في متصفحك فقط، ولا يوجد خادم مركزي. الاتصال الخارجي الوحيد هو جلب الطقس من Open-Meteo بإرسال الإحداثيات. نموذج الذكاء الاصطناعي في هذه الصفحة يعمل بالكامل على جهازك.'},
 {k:['ذكاء','نموذج','تدريب','تتعلم','chatgpt','claude'],a:()=>'في ظِل شبكة عصبية صغيرة تتدرب داخل متصفحك على تصنيف مستوى الخطر، ويمكنك تصحيحها من «مختبر التدريب». أما هذا المساعد فيجيب من قاعدة معرفة مكتوبة مسبقًا وليس نموذج لغة توليديًا. والقرار الرسمي يبقى للمعادلة ولمسؤول السلامة.'},
 {k:['مرحبا','السلام','هلا','اهلا'],a:()=>'أهلًا بك! أنا مساعد ظِل. اسألني عن الأعراض، أو الماء والراحة، أو قرار حظر الشمس، أو كيف تُحسب الدرجة.'}
];
function answer(q){const n=norm(q);let best=null,bs=0;KB.forEach(e=>{let s=0;e.k.forEach(w=>{if(n.includes(norm(w)))s+=w.length>3?2:1});if(s>bs){bs=s;best=e}});
  return best?best.a():'لم أفهم سؤالك بدقة. جرّب أحد الأسئلة المقترحة، أو اسأل عن الأعراض أو الماء أو الراحة أو حظر الشمس أو طريقة حساب الدرجة. وفي الحالات الطارئة اتصل بـ 997.'}
function say(role,txt){const l=$('#zc-log');const d=document.createElement('div');d.className='zai-m '+role;d.textContent=txt;l.appendChild(d);l.scrollTop=l.scrollHeight}
function ask(q){q=(q||'').trim();if(!q)return;say('u',q);setTimeout(()=>say('a',answer(q)),250);$('#zc-in').value=''}

/* ---------- المختبر ---------- */
function drawLoss(){const cv=$('#zl-cv');if(!cv)return;const g=cv.getContext('2d'),W=cv.width,H=cv.height;g.clearRect(0,0,W,H);const L=S.loss;
  g.strokeStyle='#e4eae5';g.lineWidth=1;for(let i=1;i<4;i++){g.beginPath();g.moveTo(0,H*i/4);g.lineTo(W,H*i/4);g.stroke()}
  if(L.length<2){g.fillStyle='#899b8d';g.font='14px Cairo,sans-serif';g.textAlign='center';g.fillText('لم يبدأ التدريب بعد',W/2,H/2);return}
  const mx=Math.max(...L);g.strokeStyle='#16765d';g.lineWidth=2.5;g.beginPath();L.forEach((v,i)=>{const x=i/(L.length-1)*(W-12)+6,y=H-8-(v/mx)*(H-20);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()}
function stats(){const el=$('#zl-stat');if(!el)return;const t=accuracy(TEST()),ex=S.examples.length?accuracy(S.examples.map(e=>({x:feats(e.v),y:e.y}))):null;
  el.innerHTML=`<span class="zai-badge">${S.epochs} دورة</span><span class="zai-badge">الدقة على الاختبار ${(t.acc*100).toFixed(1)}%</span>`+(ex?`<span class="zai-badge">دقة حالاتك ${(ex.acc*100).toFixed(0)}%</span>`:'')+(S.trainedAt?`<br>آخر تدريب: ${new Date(S.trainedAt).toLocaleString('ar-SA')}`:'<br>النموذج غير مدرَّب بعد، فتوقعاته الآن عشوائية.');
  const cm=t.cm;$('#zl-cm').innerHTML='<table class="zai-cm"><tr><th>المعادلة \\ النموذج</th>'+CL.map(c=>`<th>${CN[c]}</th>`).join('')+'</tr>'+cm.map((r,i)=>`<tr><th>${CN[CL[i]]}</th>${r.map((v,j)=>`<td style="background:rgba(22,118,93,${Math.min(.55,v/60)});font-weight:${i===j?800:500}">${v}</td>`).join('')}</tr>`).join('')+'</table>';
  const L=$('#ze-list');$('#ze-n').textContent=S.examples.length?'('+S.examples.length+')':'';
  L.innerHTML=S.examples.length?S.examples.map((e,i)=>`<div class="zai-ex"><span>${e.v.temp}°م · ${e.v.humidity}% · ${e.v.duration} د · ${e.v.exposure==='open'?'مكشوف':'مغطى'} ← <b>${CN[CL[e.y]]}</b></span><button class="btn ghost" data-del="${i}" style="padding:3px 10px">حذف</button></div>`).join(''):'<div class="empty">لا توجد حالات بعد.</div>';
  L.querySelectorAll('[data-del]').forEach(b=>b.onclick=()=>{S.examples.splice(Number(b.dataset.del),1);save();stats()})}
function readV(p){const [ex,sh]=$('#'+p+'-e').value.split('|');return {temp:Number($('#'+p+'-t').value),humidity:Number($('#'+p+'-h').value),duration:Number($('#'+p+'-d').value),exposure:ex,shade:sh}}
function compare(){const v=readV('zt'),e=engineClass(v);const o=$('#zt-out');if(!e){o.innerHTML='<div class="note">أدخل قيمًا صحيحة.</div>';return}
  const p=predict(S.net,feats(v)),k=p.indexOf(Math.max(...p));
  o.innerHTML=`<div class="zai-win"><b>المعادلة:</b> ${e.score}/100 <span class="riskpill ${CL[e.cls]}">${CN[CL[e.cls]]}</span></div><div class="zai-win"><b>النموذج:</b> <span class="riskpill ${CL[k]}">${CN[CL[k]]}</span> ${k===e.cls?'✓ متفق مع المعادلة':'⚠ مختلف عن المعادلة'}</div>`+p.map((x,i)=>`<div class="zai-prob"><b>${CN[CL[i]]}</b><i><u style="width:${(x*100).toFixed(0)}%;background:${CC[CL[i]]}"></u></i><span>${(x*100).toFixed(0)}%</span></div>`).join('')}
let busy=false;
async function train(){if(busy)return;busy=true;const btn=$('#zl-train');btn.disabled=true;const ep=Number($('#zl-ep').value),data=dataset(),st=newState(S.net);
  for(let i=0;i<ep;i++){const l=trainEpoch(S.net,data,.01,st);S.loss.push(l);S.epochs++;btn.textContent=`جارٍ التدريب ${i+1}/${ep}`;if(i%2===1){drawLoss();await new Promise(r=>setTimeout(r,0))}}
  S.trainedAt=Date.now();save();drawLoss();stats();compare();btn.disabled=false;btn.textContent='درّب النموذج';busy=false;
  if(typeof notify==='function')notify('اكتمل التدريب')}

/* ---------- تركيب الصفحة ---------- */
let mounted=false;
function mount(){if(mounted)return;const host=$('#ai-lab');if(!host)return;mounted=true;
  const st=document.createElement('style');st.textContent=CSS;document.head.appendChild(st);host.innerHTML=HTML;
  document.querySelectorAll('.zai-tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.zai-tab').forEach(x=>x.classList.toggle('on',x===b));document.querySelectorAll('.zai-pane').forEach(p=>p.classList.toggle('on',p.id==='zai-'+b.dataset.t))});
  $('#zp-go').onclick=plan;$('#zl-train').onclick=train;$('#zl-ep').oninput=e=>$('#zl-epv').textContent=e.target.value;
  $('#zl-reset').onclick=()=>{S={net:initNet(),examples:S.examples,epochs:0,loss:[],trainedAt:null};save();drawLoss();stats();compare()};
  $('#zt-go').onclick=compare;
  $('#ze-add').onclick=()=>{const v=readV('ze');const lab=Number($('#ze-l').value);if(!engineClass(v)){if(typeof notify==='function')notify('أدخل قيمًا صحيحة');return}S.examples.push({v,y:lab});save();stats();if(typeof notify==='function')notify('أُضيفت الحالة. درّب النموذج ليتعلم منها.')};
  ['ما الأعراض التي تستدعي الإسعاف؟','كيف تُحسب الدرجة؟','ماذا أفعل عند مستوى مرتفع؟','ما قرار حظر الشمس؟','هل بياناتي آمنة؟','هل تستخدمون ذكاء اصطناعي؟'].forEach(q=>{const c=document.createElement('button');c.className='zai-chip';c.textContent=q;c.onclick=()=>ask(q);$('#zc-chips').appendChild(c)});
  $('#zc-send').onclick=()=>ask($('#zc-in').value);$('#zc-in').onkeydown=e=>{if(e.key==='Enter')ask(e.target.value)};
  say('a','أهلًا! أنا مساعد ظِل. اسألني عن أعراض الإجهاد الحراري، أو الماء والراحة، أو حظر الشمس، أو طريقة حساب الدرجة. وفي الحالات الطارئة اتصل بـ 997.');
  drawLoss();stats();compare()}
window.ZAI={show(){mount()},predict:(v)=>classNow(v)};
})();

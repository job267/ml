const IG=__IGDATA__;
function igPanel(){
 const names={template:'固定问句',clarify:'监督微调',ig_entropy:'熵降奖励',ig_guard:'联合奖励'},s=IG.stats,ver=serial;
 $('sub').textContent='单轮强制追问 · 八类意图 · 固定 SVM 温度 · 独立于成本场景';
 $('body').innerHTML='<article class=showcase><h2>用户回答后，我们更接近正确意图了吗？</h2>选一条策略生成问题，再补充一句回答。熵下降表示分布更集中，选填真实意图后还能检查判断是否改善。</article>'+
 '<div class=two><article><h2>01　'+(live?'现场对话':'离线回放')+'</h2><select id=igK><option value=ig_guard>联合奖励</option><option value=ig_entropy>熵降奖励</option><option value=clarify>监督微调</option></select>'+
 '<input type=text id=igX maxlength=96><button class=primary id=igGo>生成追问</button><p id=igQ></p><input type=text id=igA maxlength=96 placeholder="请用虚构信息回答"><button id=igSubmit>计算回答收益</button><p>真实意图（可选）</p><select id=igY><option value=-1>未知，仅查看熵降</option>'+data.labels.map((x,i)=>'<option value='+i+'>'+x+'</option>').join('')+'</select><p class=hint>请勿输入个人资料或订单编号。反馈不保存，不在线更新权重。'+(live?'首次加载模型可能需要一分钟。':'固定演示输入，启动本地服务可自由输入。')+'</p></article><article><h2>02　实际观测</h2><div id=igGain></div></article></div>'+
 '<div class=two><article><h2>回答前</h2><div id=igBefore></div></article><article><h2>回答后</h2><div id=igAfter></div></article></div>'+
 '<article style="overflow:auto"><h2>03　离线模拟对照 · 220 条有补充发言的测试片段</h2><table><tr><th>策略</th><th>合规率</th><th>期望熵降 / bit</th><th>Brier 改善</th><th>期望准确率</th></tr>'+Object.entries(s.rows).map(([k,r])=>'<tr><td>'+names[k]+'</td><td>'+pct(r.valid)+'</td><td>'+r.h.toFixed(4)+'</td><td>'+r.b.toFixed(4)+'</td><td>'+(100*r.acc).toFixed(2)+'%</td></tr>').join('')+'</table><p>首句准确率 '+pct(s.base.prior)+'。模拟器按问答相关性决定展示历史补充信息的概率。真实配对与错配的区分 AUC 为 '+fix(s.test_auc)+'，仅有 26 对。联合奖励相对监督微调的准确率差为 +0.096 个百分点，95% 区间为 [−0.284, +0.483]。把所有合规问题的展示概率设为 50% 后，四组均为 78.86%。以上估计不能代表真实用户会怎样回答。</p></article>';
 let result,answered,id=0;
 function reset(){
   id++;result=null;answered=false;
   $('igQ').textContent='';$('igA').value='';$('igSubmit').disabled=true;$('igGo').disabled=false;
   $('igBefore').textContent='等待提问';$('igAfter').textContent='等待回答';$('igGain').textContent='熵降 = 回答前的熵 − 回答后的熵。正值表示分类器更确定。';
 }
 function render(){
   if(!result)return;
   const {pre:p,post:r,H,dup}=result,y=+$('igY').value,h=H[0]-H[1];
   $('igBefore').innerHTML=bars(p);
   $('igGain').innerHTML='<h2>'+fix(H[0])+' bit'+(answered?' → '+fix(H[1])+' bit':'')+'</h2>';
   if(!answered)return;
   $('igAfter').innerHTML=bars(r);
   let msg='<h2>熵降　'+fix(h)+' bit</h2><p>纯熵奖励　'+fix(h/3-.04-.08*dup)+'</p>';
   if(y>=0){
     const loss=a=>a.reduce((v,x,i)=>v+(x-Number(i===y))**2,0),hit=a=>Number(a.indexOf(Math.max(...a))===y),b=loss(p)-loss(r);
     msg+='<p>真实类概率　'+pct(p[y])+' → '+pct(r[y])+'</p><p>Brier 改善　'+fix(b)+'　·　联合奖励　'+fix(.1*h+.5*b+.3*(hit(r)-hit(p))-.04-.08*dup)+'</p><b>'+(h>0&&b<0?'警示：更确定，但概率误差更大。':(hit(r)?'回答后分类正确':'回答后分类错误'))+'</b>';
   }
   $('igGain').innerHTML+=msg+'<p class=hint>这里使用实际输入的回答，直接计分，不乘模拟概率。含每问 0.04 的成本及重复惩罚。</p>';
 }
 async function run(second){
   const k=$('igK').value,text=$('igX').value.trim(),reply=second?$('igA').value.trim():'';
   if(!text||second&&!reply)return;
   if(!second)reset();
   const n=++id;
   $('igGo').disabled=$('igSubmit').disabled=true;
   $('igQ').textContent='正在计算…';
   try{
     let x=IG.demo.rows[k];
     if(live){
       const res=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:'ig',policy:k,text,reply})});
       if(!res.ok)throw Error();x=await res.json();
     }
     if(n!==id||ver!==serial)return;
     if(second&&x.question!==result.question)throw Error();
     answered=second;result=x;
     $('igQ').textContent=x.question||'生成内容未通过过滤，请换一种表述。';
     $('igSubmit').disabled=!x.question;
     if(!live)$('igA').value=IG.demo.reply;
     render();
   }catch(e){if(n===id&&ver===serial){reset();$('igQ').textContent='请求失败，请检查服务并重新提问。'}}
   finally{if(n===id&&ver===serial)$('igGo').disabled=false}
 }
 $('igX').value=IG.demo.text;$('igX').readOnly=$('igA').readOnly=!live;
 $('igX').oninput=reset;$('igK').onchange=reset;$('igY').onchange=render;
 $('igA').oninput=()=>{if($('igSubmit').disabled&&result&&result.question){id++;$('igQ').textContent=result.question;$('igGo').disabled=$('igSubmit').disabled=false}if(answered){answered=false;$('igAfter').textContent='等待重新计算';render()}};
 $('igGo').onclick=()=>run(false);$('igSubmit').onclick=()=>run(true);reset();
 if(!live){run(false).then(()=>{if(ver===serial)run(true)})}
}

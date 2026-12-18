const learned=__LEARNED__;
function chat(){
  let turns=[], first='', pending='',generation=++serial;
  $('body').innerHTML='<article class="showcase"><div class=row><h2>下一句，该问什么？</h2><small>Qwen3-0.6B　·　多轮澄清 LoRA</small></div><p>先判断是否值得询问，再从当前对话生成一句问题。每次最多追问两轮。</p></article>'+
  '<div class=two><article><div class=row><h2>对话工作区</h2><button id=restart>新对话</button></div>'+
  '<select id=decision><option value=learned>限频判断 + 四候选择问</option><option value=greedy>原始判断 + 贪心生成</option><option value=force>强制生成首个问题（对照）</option></select>'+
  '<details id=hist style="margin:12px 0"><summary>加入已有对话（可选）</summary><input id=prev type=text maxlength=96 placeholder="上一轮用户发言"><input id=agent type=text maxlength=96 placeholder="上一轮客服发言"></details>'+
  '<div id=chatlog></div><div id=samples></div><input type=text id=utter maxlength=96 placeholder="例如：我买的东西有问题"><button id=send class=primary>提交当前发言</button><div id=wait class=hint></div>'+
  '<p class=hint>请勿输入身份、联系方式或订单编号。程序不实际办理业务。自动判断只依据模型分差，不受页面上方成本场景影响。</p></article>'+
  '<article><h2>模型为什么这样选？</h2><div id=explain><p>Y 表示询问，N 表示结束澄清。Y 与 N 的分数差达到验证集阈值时，模型开始生成。下方分类器独立工作。默认模式在用户补充后，若类别最高概率达到 90%，则提前停止。</p><small>默认在四个候选中筛除重复和敏感问题；原始模式采用贪心解码。可用强制生成观察同一条输入的备选问法。</small></div></article></div>'+
  '<article><h2>时机判断 · 884 个测试决策点</h2><div class=scroll><table><tr><th>模型</th><th>精确率</th><th>召回率</th><th>F1</th><th>平均精度 AP</th></tr>'+
  Object.entries({base:'原始 Qwen',last:'字符模型 · 末句',classic:'字符模型 · 含历史',short:'微调 Qwen · 末句',joint:'微调 Qwen · 含历史'}).map(([k,label])=>{let m=learned.metrics.timing[k];return '<tr class="'+(k==='joint'?'mark':'')+'"><td>'+label+'</td><td>'+pct(m.precision)+'</td><td>'+pct(m.recall)+'</td><td>'+fix(m.f1)+'</td><td>'+fix(m.ap)+'</td></tr>'}).join('')+'</table></div><p class=hint>根据真实客服行为构造弱标签，阈值只由验证集选择。多轮分类模仿不代表追问一定有帮助。</p></article>'+
  '<article><h2>问句生成 · 181 条参考问句</h2><div class=scroll><table><tr><th>方法</th><th>字符双字 F1</th><th>不同问句数</th><th>与训练问句相同</th><th>形式合格</th></tr>'+
  Object.entries({fixed:'旧固定问句',base:'原始 Qwen',short:'微调 Qwen · 末句',joint:'微调 Qwen · 含历史'}).map(([k,label])=>{let m=learned.metrics.generation[k];return '<tr><td>'+label+'</td><td>'+fix(m.overlap)+'</td><td>'+m.distinct+'</td><td>'+m.copied+'</td><td>'+m.form+'</td></tr>'}).join('')+'</table></div><p class=hint>对所有参考追问强制生成，字符重合度仅用于量化措辞接近程度。形式检查不评价语义。</p></article>';
  let m=learned.metrics.timing.limit,e=learned.metrics.ranked;
  $('body').insertAdjacentHTML('beforeend','<article><h2>限频与候选筛选</h2><p>验证集按是否有历史分别限制追问频率。测试中发起 '+(m.matrix[0][1]+m.matrix[1][1])+' 次，精确率 '+pct(m.precision)+'，召回率 '+pct(m.recall)+'。四候选筛选在 181 条参考追问中保留 '+e.n+' 条，出现 '+e.distinct+' 种不同措辞。</p><small>限频减少打扰，但可能漏掉必要的追问。筛选后无合适问句时提示人工复核。</small></article>');
  $('restart').onclick=chat;
  let say=(role,text)=>{let e=document.createElement('div');e.className='stage';let h=document.createElement('b'),v=document.createElement('p');h.textContent=role;v.textContent=text;e.append(h,v);$('chatlog').append(e)};
  function show(o){
    if(o.question){pending=o.question;say('模型追问',pending);$('utter').placeholder='回答模型的问题';$('send').textContent='补充回答'}
    else{say('处理建议',o.answer);$('utter').disabled=true;$('send').hidden=true}
    $('explain').innerHTML='<span class=tag>'+(o.stopped?'补充后分类置信度 ≥ 90%，规则停止':o.forced?'强制对照':o.decision?'模型倾向追问':'模型倾向结束')+'</span><p>动作分差 <b>'+fix(o.score)+'</b>　阈值 '+fix(o.threshold)+'</p><p class=hint>已完成 '+o.round+' 轮追问。分差不是概率。若达到上限或输出未通过检查，系统建议人工复核。</p><h2>八类意图 · SVM 估计</h2>'+bars(o.p)
  }
  learned.samples.forEach(v=>{let b=document.createElement('button');b.className='tag';b.textContent=v.text;b.onclick=()=>{if(live){$('utter').value=v.text;$('utter').focus()}else{$('chatlog').innerHTML='';say('示例',v.text);show(v.result)}};$('samples').append(b)})
  if(!live){$('wait').textContent='离线模式 · 点击上方示例回放实测输出。自由输入请运行 start_lab.ps1 并访问 http://127.0.0.1:8757/#ask';$('send').hidden=true;$('utter').hidden=true;$('decision').disabled=true;$('hist').hidden=true;return}
  $('utter').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('send').click()};
  $('send').onclick=async()=>{
    let text=$('utter').value.trim();if(!text)return;
    if(!first&&!!$('prev').value.trim()!==!!$('agent').value.trim()){$('wait').textContent='请同时填写上一轮用户和客服发言，或将两项都留空。';return}
    let next=first?[...turns,{q:pending,r:text}]:[];
    $('send').disabled=true;$('utter').disabled=true;$('decision').disabled=true;$('hist').hidden=true;$('samples').hidden=true;$('wait').textContent='本机生成中，第一次加载权重可能需要约一分钟…';
    try{
      let r=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:$('decision').value,text:first||text,prev:$('prev').value,agent:$('agent').value,turns:next})});
      if(!r.ok)throw Error();
      let o=await r.json();if(generation!==serial)return;
      if(!first){first=text;if($('prev').value){say('用户 · 历史',$('prev').value);say('客服 · 历史',$('agent').value)}}
      turns=next;say('用户',text);$('utter').value='';$('utter').disabled=false;$('wait').textContent='';show(o);$('utter').focus()
    }catch(e){if(generation===serial){$('wait').textContent='请求未完成，请检查 GPU 环境或重新开始。';$('utter').disabled=false}}
    finally{if(generation===serial)$('send').disabled=false}
  }
}

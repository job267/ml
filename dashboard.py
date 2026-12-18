from routing import load
import json
from pathlib import Path
rows={k:{method:{n:v[n] for n in ('calls','reviews','wrong','accuracy','loss')} for method,v in value.items()} for k,value in load('routes').items()}
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>谁来处理这张工单？</title>
<style>body{background:#f4f4ee;color:#143534;font:16px/1.6 system-ui;margin:0}main{max-width:1000px;padding:4vw;margin:auto}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-2px;margin:8px 0}small{color:#426961}section{background:white;padding:20px;margin:18px 0;border-radius:12px}select{font:inherit;padding:7px;color:inherit;border:1px solid #abc4c1;border-radius:6px;margin-right:14px}button{cursor:pointer;background:#11594f;color:white;border:none;font:inherit;padding:6px 13px;border-radius:7px;margin:4px}button[aria-pressed=true]{background:#ffc368;color:#143534}table{width:100%;border-collapse:collapse;min-width:660px}td,th{text-align:right;padding:10px;border-bottom:1px solid #e2e7e6;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}tr.best{background:#def5ed}div.bar{display:flex;border-radius:5px;overflow:hidden;height:24px}h2{font-size:21px}b{color:#086452}.scroll{overflow:auto}footer{font-size:14px;color:#44635d}</style>
<main><small>机器学习实验室　 /　 CSDS · 428 条工单回放</small><h1>谁来处理这张工单？</h1>
<p>先用 SVM 快速判断，再决定是否调用 Qwen，或请人工复核。改变成本假设，查看同一批工单的分流结果。</p>
<section><label>第二个模型 <select id="model"><option value="continued">继续 SFT</option><option value="dpo">单负例 DPO</option></select></label><span id="buttons"></span><p id="scenario"></p></section>
<section><h2 id="headline"></h2><div class="scroll"><table><thead><tr><th>策略</th><th>调用 Qwen</th><th>转人工</th><th>自动覆盖率</th><th>自动准确率</th><th>误分</th><th>平均代价 ↓</th></tr></thead><tbody id="rows"></tbody></table></div><p><small>绿色标记当前场景的最低样本代价。自动准确率只计算未转人工的请求。调用 Qwen 后仍可能转人工。</small></p></section>
<section><h2>两阶段策略如何分配 428 条请求</h2><div class="bar" id="bar"></div><p id="counts"></p><p id="reason"></p></section>
<footer>误分一次记 1。平均代价 =（自动误分数 + 人工成本 × 复核数 + 模型调用成本 × 调用数）÷ 428。人工成本代表复核后结束流程的总假设代价。未测量人工正确率、时延或真实费用。各场景在验证集分别拟合，测试集只做回放。此页面不连接真实客服系统。</footer></main>
<script>const d=DATASET,scenes=[['常规',0.25,0.02],['复核便宜',0.1,0.02],['人工繁忙',0.5,0.02],['免费推理',0.25,0],['昂贵推理',0.25,0.1]],labels={svm:'只用 SVM',qwen:'只用 Qwen',cascade:'低分差转 Qwen',review:'低分差转人工',logistic:'监督风险预测',policy:'两阶段策略'};let s=0;const get=id=>document.getElementById(id),pc=x=>(100*x).toFixed(2)+'%';
function draw(){
const [name,h,c]=scenes[s],m=d[get('model').value+'_'+h+'_'+c],a=m.policy;
get('buttons').innerHTML=scenes.map((v,i)=>'<button aria-pressed="'+(s===i)+'" onclick="s='+i+';draw()">'+v[0]+'</button>').join('');
get('scenario').textContent='相对代价　误分 1　·　人工复核 '+h+'　·　调用 Qwen '+c;
const best=Object.keys(m).sort((a,b)=>m[a].loss-m[b].loss)[0];
get('headline').textContent='本场景代价最低：'+labels[best];
get('rows').innerHTML=Object.entries(m).map(([k,v])=>'<tr class="'+(k===best?'best':'')+'"><td>'+labels[k]+'</td>'+[v.calls,v.reviews,pc(1-v.reviews/428),pc(v.accuracy),v.wrong,v.loss.toFixed(4)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
const counts=[428-a.reviews-a.wrong,a.reviews,a.wrong];
get('bar').innerHTML=counts.map((v,i)=>'<span style="width:'+pc(v/428)+';background:'+['#10796b','#efb33c','#c54e42'][i]+'"></span>').join('');
get('counts').textContent='自动正确 '+counts[0]+'　｜　人工复核 '+counts[1]+'　｜　自动误分 '+counts[2];
get('reason').textContent='两阶段策略调用了 '+a.calls+' 次 Qwen。相对只用 SVM，平均代价变化 '+(a.loss-m.svm.loss).toFixed(4)+'。可切换成本场景观察调用量的变化。'}
get('model').onchange=draw;draw();</script></html>"""
Path('分流实验台.html').write_text(html.replace('DATASET',json.dumps(rows)),encoding='utf8')


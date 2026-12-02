import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join} from "node:path";
import {withMarie} from "./marie-session.mjs";

const [binary, source, stdlib, fixturePath, output] = process.argv.slice(2);
assert.ok(output, "usage: node marie-series.mjs HOST MARIE.DEC STDLIB FIXTURES NEW_OUTPUT_DIR");
mkdirSync(output);
const fixtureBytes = readFileSync(fixturePath);
const fixture = JSON.parse(fixtureBytes);
const cues = ["marie-10x10", "pilot-17", "pilot-29", "heldout-43", "shuffled-43"];
const truth = cues.map(name => fixture.patterns.find(p => p.name === name).cells);
const trainedCues = [0,1,2];
const unknown = 9;
const panel = [1,2,3,4,5,6,7,8];
const category = i => {
    const r = Math.floor(i/10), c = i%10;
    return r === c || r+c === 9 ? "diagonal" : "offDiagonal";
};
assert.ok(panel.every(i => category(i) === "offDiagonal"));
const SHA = bytes => createHash("sha256").update(bytes).digest("hex");
const sourceDigest = SHA(readFileSync(source));
const inputDigest = SHA(fixtureBytes);
const labels = [-2,-1,0,1,2];
const index = label => label === unknown ? 5 : label+2;
const nameOf = n => ["COLD","COOL","SAFE","WARM","HOT","UNKNOWN"][index(n)];
const cells = Array.from({length:100}, (_,i)=>i);
const map = [...cells];
let seed = 0x8B41A2D7;
for (let i=99; i>0; i--) {
    seed = (Math.imul(1664525,seed) + 1013904223) >>> 0;
    const j = seed % (i+1);
    [map[i],map[j]] = [map[j],map[i]];
}
const evidence = {teaches:[],queries:[],names:[],controls:[]};
const plan = {order:cues,pretraining:trainedCues,trainingCellOrder:cells,panel,capacities:[[25,75],[100,100],[100,300]],
    heldout:[3,4],scramblePermutationFromOriginalToTrainingCell:map,fixtureSha256:inputDigest,sourceSha256:sourceDigest};
const save = (name, bytes) => writeFileSync(join(output,name),bytes,{flag:"wx"});
save("protocol.json",JSON.stringify(plan,null,2)+"\n");
const allMetrics = {};
function emptyScore() {
    return {questions:0,correct:0,unknown:0,topTiesWithEvidence:0,matrix:Array.from({length:5},()=>Array(6).fill(0))};
}
function grade(key, cue, cell, pred, tie=false) {
    const title = cues[cue];
    const suite = allMetrics[key] ??= {};
    const block = suite[title] ??= {all:emptyScore(),diagonal:emptyScore(),offDiagonal:emptyScore()};
    for (const s of [block.all,block[category(cell)]]) {
        const answer=truth[cue][cell];
        s.questions++;
        s.correct+=Number(pred===answer);
        s.unknown+=Number(pred===unknown);
        s.topTiesWithEvidence+=Number(tie);
        s.matrix[index(answer)][index(pred)]++;
    }
}
async function read(client, arm, stage, cue, cell, mode, metrics=null) {
    const reply = await client.ok(`read ${cue} ${cell} ${mode}`);
    assert.equal(reply.length,4);
    const [pred,bank,peak,runner]=reply;
    assert.ok(labels.includes(pred)||pred===unknown);
    assert.ok([0,1,2].includes(bank));
    assert.ok(peak>=runner);
    if (pred!==unknown) assert.ok(bank>0 && peak>runner);
    if (mode===3) assert.ok(pred===unknown && bank===0);
    if (mode===2) assert.ok(bank===0 || bank===2);
    if (mode===1) assert.ok(bank===0 || bank===1);
    const targetTruth = arm === "matched"
        ? (cell===0 && (cue===0 || cue===1) ? (cue===0 ? 2 : -2) : null)
        : truth[cue][cell];
    evidence.queries.push({arm,stage,cue,cell,mode,reply,truth:targetTruth});
    if (metrics!==null) grade(metrics,cue,cell,pred,bank!==0 && peak===runner);
    return reply;
}
async function train(client, arm, scramble) {
    for (const cue of trainedCues) {
        for (const original of cells) {
            const cell = scramble ? map[original] : original;
            const label = truth[cue][original];
            await client.ok(`teach ${cue} ${cell} ${label}`);
            evidence.teaches.push({arm,cue,cell,label,original});
        }
    }
}
const majorityCounts = labels.map(label=>trainedCues.reduce((n,cue)=>n+truth[cue].filter(x=>x===label).length,0));
const majority = labels[majorityCounts.indexOf(Math.max(...majorityCounts))];
function predictBaseline(cue,cell,kind) {
    if (kind==="global-majority") return majority;
    if (kind==="exact-name-lookup") return trainedCues.includes(cue) ? truth[cue][cell] : unknown;
    const counts = labels.map(label=>trainedCues.filter(i=>truth[i][cell]===label).length);
    const max = Math.max(...counts);
    return counts.filter(x=>x===max).length===1 ? labels[counts.indexOf(max)]:unknown;
}
for (const cue of [0,1,2,3,4]) for (const cell of cells) {
    for (const kind of ["global-majority","exact-name-lookup","coordinate-plurality"]) {
        grade(kind,cue,cell,predictBaseline(cue,cell,kind));
    }
}

async function runArm(name, shared, local, trained, scramble=false) {
    return withMarie(binary,source,stdlib,shared,local, async client=>{
        const initial = await client.ok("stats");
        assert.equal(initial[0],0);
        assert.deepEqual(initial.slice(1,3),[shared,local]);
        if (trained) await train(client,name,scramble);
        const before = await client.ok("stats");
        assert.equal(before[0],trained ? 300 : 0);
        assert.ok(before[3]<=shared && before[4]<=local);
        const localPredictions = [];
        if (trained && !scramble) {
            for (const cue of trainedCues) {
                localPredictions[cue]=[];
                for (const cell of cells) {
                    await read(client,name,"cue-only",cue,cell,0,name+"-prefer-local");
                    const localOnly = await read(client,name,"cue-only",cue,cell,2,name+"-local-only");
                    localPredictions[cue].push(localOnly[0]);
                }
            }
            for (const cue of [0,1,2,3,4]) {
                const observed = panel.map(i=>truth[cue][i]);
                const result = await client.ok(`name 0,1,2 ${panel.join(",")} ${observed.join(",")}`);
                assert.equal(result.length,3);
                const tallies = trainedCues.map(i=>panel.reduce((score,k,j)=>{
                    const predicted=localPredictions[i][k];
                    return score+(predicted===unknown ? 0 : predicted===observed[j] ? 1 : -1);
                },0));
                const max=Math.max(...tallies);
                const matches=tallies.filter(n=>n===max).length;
                const expected=max>0 && matches===1 ? trainedCues[tallies.indexOf(max)] : -1;
                assert.equal(result[0],expected);
                evidence.names.push({arm:name,actual:cue,candidateCues:trainedCues,panel,observed,scores:tallies,result});
            }
        }
        if (shared===100 && local===300) {
            for (const cue of [3,4]) {
                for (const cell of cells) {
                    const sharedRead = await read(client,name,"never-trained",cue,cell,1,name+"-heldout");
                    if (trained && !scramble) {
                        assert.deepEqual(await read(client,name,"never-trained",cue,cell,0),sharedRead);
                        const removed = await read(client,name,"never-trained",cue,cell,3,name+"-removed");
                        assert.equal(removed[0],unknown);
                        assert.deepEqual(await read(client,name,"restoration",cue,cell,1),sharedRead);
                    }
                }
            }
        }
        const after=await client.ok("stats");
        assert.deepEqual(after,before);
        return {arm:name,initial,before,after,trained,scramble};
    });
}
const arms=[];
for (const [shared,local] of plan.capacities) arms.push(await runArm("slots-"+shared+"-"+local,shared,local,true));
arms.push(await runArm("fresh",100,300,false));
arms.push(await runArm("scrambled",100,300,true,true));

await withMarie(binary,source,stdlib,100,300,async client=>{
    const initial=await client.ok("stats");
    for (const command of ["teach -1 0 0","teach 0 -1 0","teach 0 100 0","teach 0 0 3","read -1 2 0","read 0 100 0","read 0 0 4","bogus"]) {
        const result=await client.raw(command);
        assert.match(result,/^ERR/);
        assert.deepEqual(await client.ok("stats"),initial);
        evidence.controls.push({command,result,unchanged:true});
    }
    for (const [cue,label] of [[0,2],[1,-2]]) {
        await client.ok(`teach ${cue} 0 ${label}`);
        evidence.teaches.push({arm:"matched",cue,cell:0,label,original:0});
    }
    const matchedBefore=await client.ok("stats");
    const a=await read(client,"matched","targeted-conflict",0,0,2);
    const b=await read(client,"matched","targeted-conflict",1,0,2);
    assert.equal(a[0],2);
    assert.equal(b[0],-2);
    const transferred=await read(client,"matched","shared-conflict",3,0,1);
    assert.equal(transferred[0],unknown);
    for (const [cue,original] of [[0,a],[1,b]]) {
        assert.equal((await read(client,"matched","removed",cue,0,3))[0],unknown);
        assert.deepEqual(await read(client,"matched","restored",cue,0,2),original);
    }
    const absent=await read(client,"matched","untouched",0,1,2);
    assert.equal(absent[0],unknown);
    assert.deepEqual(await client.ok("stats"),matchedBefore);
    evidence.controls.push({matchedCueConflict:[a,b],sharedTie:transferred,unknownCoordinate:absent});
});

for (const [group,rows] of Object.entries(evidence)) {
    save(group+".jsonl",rows.map(r=>JSON.stringify(r)+"\n").join(""));
}
save("counts.json",JSON.stringify(allMetrics,null,2)+"\n");
const capacityRows=arms.filter(a=>a.trained&&!a.scramble).map(arm=>{
    const named=allMetrics[arm.arm+"-prefer-local"];
    const local=allMetrics[arm.arm+"-local-only"];
    return {arm:arm.arm,total:300,correct:trainedCues.reduce((n,i)=>n+named[cues[i]].all.correct,0),
        unknown:trainedCues.reduce((n,i)=>n+named[cues[i]].all.unknown,0),
        localCorrect:trainedCues.reduce((n,i)=>n+local[cues[i]].all.correct,0),
        localUnknown:trainedCues.reduce((n,i)=>n+local[cues[i]].all.unknown,0),
        correctlyNamed:evidence.names.filter(x=>x.arm===arm.arm && x.actual<3 && x.actual===x.result[0]).length,
        falseNamesOnNovelPanels:evidence.names.filter(x=>x.arm===arm.arm && x.actual>=3 && x.result[0]>=0).length};
});
const heldoutCounts={};
for (const lane of ["slots-100-300-heldout","fresh-heldout","scrambled-heldout","slots-100-300-removed","global-majority","coordinate-plurality","exact-name-lookup"]) {
    const brief = v=>({correct:v.correct,unknown:v.unknown,questions:v.questions,topTiesWithEvidence:v.topTiesWithEvidence});
    heldoutCounts[lane]=Object.fromEntries([3,4].map(i=>{
        const t=allMetrics[lane][cues[i]];
        return [cues[i],{all:brief(t.all),diagonal:brief(t.diagonal),offDiagonal:brief(t.offDiagonal)}];
    }));
}
const summary={fixtureSha256:inputDigest,decSha256:sourceDigest,globalMajority:nameOf(majority),
    capacities:capacityRows,heldout:heldoutCounts,states:arms,reads:evidence.queries.length,teachRequests:evidence.teaches.length,
    blindPanelReads:evidence.names.length,probeWrites:0,invalidRequests:evidence.controls.filter(x=>x.unchanged).length};
save("summary.json",JSON.stringify(summary,null,2)+"\n");
console.log(JSON.stringify({capacities:capacityRows,heldout:heldoutCounts,reads:summary.reads}));

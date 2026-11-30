"""Numerical ports of frozen ATT formulas. Every route declares its source and scope.

No fitting to benchmark measurements; no synthesized slope or fallback for an unknown API.
The formula unit follows the upstream pipe-cycle contract, not a guessed clock conversion.
"""
import json
import math
import struct
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIDTH = {"float16":2,"float32":4,"int16":2,"int32":4,"int64":8,"uint8":1,"bool":1}
COMPARISONS = {"Eq","Ne","Gt","Ge","Lt","Le"}
DIRECT = {n:n for n in ("Abs","Add","Sub","Mul","Div","Erf","Exp","Reciprocal","Relu","Rsqrt","Sign","Sqrt","Tanh","Cast","Ub2ub")}
DIRECT.update(Neg="Muls", Maximum="Max", Minimum="Min", ZerosLike="Duplicate")
# These are explicitly registered kUnitVector in ascir_api_perf_v1.cpp, not newly invented estimates.
V1_PLACEHOLDERS = {"Ln","Isnan","IsFinite","Max","Mean","Prod","Any","All","Sigmoid","Pow",
                   "ClipByValue","LeakyRelu","BitwiseAnd","Transpose","FloorDiv","Gelu"}
V1_SOURCE = "models/source/att/gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp"
COMMON_SOURCE = "models/source/att/gen_model_info/api_perf_register/ascendc_api_perf.cpp"
V2_SOURCE = "models/source/v35/att/api_perf_register/ascendc_regbase_perf.cpp"


class NotComparable(ValueError):
    def __init__(self, reason, source, raw_value=None):
        super().__init__(reason)
        self.reason, self.source, self.raw_value = reason, source, raw_value


@lru_cache(maxsize=None)
def table(name):
    return json.loads((ROOT / "models" / name).read_text())


def f32(value):
    return struct.unpack("<f",struct.pack("<f",value))[0]


def default_dtype(dtype):
    if dtype in {"int32","uint32","int64","uint64","float32"}: return "float32"
    return "float16"


def params(version, op, src, dst=None):
    entry = table(version + "_table.json")[op]
    dst = src if dst is None else dst
    key = src + "to" + dst
    if key not in entry["model_params"]:
        key = default_dtype(src) + "to" + default_dtype(dst)
    if key not in entry["model_params"]:
        raise NotComparable(f"upstream_table_has_no_dtype:{op}:{src}->{dst}",version + "_table.json")
    return entry["model_type"], {k:f32(v) for k,v in entry["model_params"][key].items()}


def linear(version, op, src, count, dst=None):
    kind,p = params(version,op,src,dst)
    if kind != "SimpleLinear": raise ValueError(f"{op} is not a linear model")
    return p["k"]*count+p["b"]


def result(value, source, kind="att_formula", note="", scope="AIV_VEC"):
    if not math.isfinite(value) or value < 0:
        raise NotComparable("upstream_formula_nonfinite_or_negative",source,value)
    return dict(status="ok",reason="",value=value,raw_value=value,unit="cycles",scope=scope,
                model_kind=kind,source=source,note=note,
                unit_basis="upstream pipe-cycle contract; no clock-frequency conversion")


def dma(case, version):
    name,n,dtype = case["instruction"],case["params"]["count"],case["inputs"][0]["dtype"]
    size=WIDTH[dtype];byte_count=n*size
    if name=="Load":
        key=("Load" if byte_count>=25000 else "LoadSmallBlk") if version=="v1" else (
            "LoadSingleCore" if n>256 else "LoadSmallBlkSingleCore")
    elif version=="v1":
        key="Store" if n%(32//size)==0 else "StoreLargeBlk" if n>512 else "StoreMiddleBlk" if n>32//size else "StoreSmallBlk"
    else:key="Store"
    kind,p=params(version,key,dtype)
    if kind=="StoreFunc":
        value=(p["ak"]+p["ab"])*byte_count+p["bk"]+p["bb"]+p["h"]
    else:
        t=p["a"]+p["b"] # block_dim is explicitly 1 in the benchmark contract
        value=byte_count/t+p["h"]+p["hl"]*(256-(p["h"]+512/t))
    return result(value,version+"_table.json#"+key, note="node pipe cost; graph-level pipe startup excluded",
                  scope="AIV_MTE2" if name=="Load" else "AIV_MTE3")


def reduce_extreme_v1(case, op):
    dtype=case["inputs"][0]["dtype"]
    a,r=case["inputs"][0]["shape"]
    block=Fraction(32,WIDTH[dtype])
    # Preserve symbolic rational division from upstream. Do not insert integer truncation absent in source.
    repeats=Fraction(a,255); tail=a-repeats*255
    blocks=r/block; remainder=r-blocks*block
    padded=math.ceil(remainder/(remainder+1))
    l=lambda k,n:linear("v1",k,dtype,n)
    return l("Adds",a*block)+blocks*l(op,a*block)+padded*repeats*l(op,255)+padded*l(op,tail)+l("BlockReduce"+op,a*block)


def broadcast_v1(case):
    dt=case["inputs"][0]["dtype"];src=case["inputs"][0]["shape"];a,b=case["output"]["shape"]
    l=lambda op,n:linear("v1",op,dt,n)
    rpt=Fraction(256,WIDTH[dt]);blk=Fraction(32,WIDTH[dt])
    if src==[1,1]:return l("Duplicate",a*b)
    if src[0]==1:
        loops=Fraction(a,255);tail=a-loops*255
        return loops*l("Copy",255*rpt)+math.ceil(tail/(tail+1))*l("Copy",tail*rpt)
    def aligned(first):
        br=Fraction(math.ceil(first/8)*8)
        max_br=254 if WIDTH[dt]==2 else 255
        loops=br/max_br;tail=br-loops*max_br
        bc=loops*l("Brcb",max_br*blk)+math.ceil(tail/(tail+1))*l("Brcb",tail*blk)
        loops=Fraction(first)/255;tail=first-loops*255
        return bc+loops*l("Copy",255*rpt)+math.ceil(tail/(tail+1))*l("Copy",tail*rpt)
    per=8192/blk;loops=a/per;tail=a-per*loops
    return loops*aligned(per)+math.ceil(tail/(tail+1))*aligned(tail)


def predict_v1(case):
    name=case["instruction"];n=case["params"]["count"]
    dt=case["inputs"][0]["dtype"];out=case["output"]["dtype"]
    if name in V1_PLACEHOLDERS:
        return result(1.0,V1_SOURCE+"#kUnitVector",kind="upstream_placeholder",
                      note="upstream explicitly has no dedicated model; constant 1 is not an accuracy-validated model")
    if name in DIRECT:
        return result(linear("v1",DIRECT[name],dt,n,out),COMMON_SOURCE+"#"+DIRECT[name]+"Perf")
    if name in {"Load","Store"}:return dma(case,"v1")
    if name in {"ReduceMax","ReduceMin","ArgMax","ArgMaxMultiRPhase1","ArgMaxMultiRPhase2"}:
        value=reduce_extreme_v1(case,"Min" if name=="ReduceMin" else "Max")
        return result(value,V1_SOURCE+"#ReduceMaxPerf/ReduceMinPerf",
                      note="upstream limited AR model; ArgMax phases reuse Max; scalar handling not separately modeled")
    if name in {"ReduceSum","ReduceMean","ReduceProd"}:
        raise NotComparable("upstream_v1_reduce_formula_is_RA_but_benchmark_is_AR",V1_SOURCE+"#ReduceSumPerf/ReduceProdPerf")
    if name in {"ReduceAny","ReduceAll"}:
        raise NotComparable("upstream_v1_logical_reduce_rejects_uint8_benchmark",V1_SOURCE+"#ReduceAnyApi/ReduceAllApi")
    if name in {"Sum","Min"}:
        raise NotComparable("registered_WholeReduce_primitive_differs_from_benchmark_highlevel_AR",COMMON_SOURCE+"#WholeReduce")
    if name in COMPARISONS:
        one=256/WIDTH[dt];ext=math.ceil(n/one);count=n if ext>1 else one
        suffix="Aligned" if (count*one)%512==0 else "Unaligned"
        cost=sum(linear("v1",k,dt,count) for k in ("Compare"+name.upper()+suffix,"Duplicate","Select"))
        cost+=linear("v1","Cast",dt,count,out)
        return result(cost*f32(1.245),V1_SOURCE+"#CompareNormalPerf",note="original 1.245 adjustment and dtype fallback retained")
    if name in {"LogicalAnd","LogicalOr"}:
        per=4096;loops=Fraction(n,per);tail=n-loops*per
        def block(count):
            return (2*linear("v1","Cast",out,count,"float16")+
                    linear("v1","Mul" if name=="LogicalAnd" else "Max","float16",count)+
                    linear("v1","Cast","float16",count,"uint8"))
        return result(loops*block(per)+block(tail),V1_SOURCE+"#LogicalCommonApi")
    if name=="LogicalNot":
        per=4080;loops=Fraction(n,per);tail=n-loops*per
        def block(count):
            return 2*linear("v1","Abs","float16",count)+linear("v1","Min","float16",count)+linear("v1","Sub","float16",count)
        return result(linear("v1","Duplicate","float16",16)+loops*block(per)+block(tail),V1_SOURCE+"#LogicalNotApi")
    if name=="Broadcast":return result(broadcast_v1(case),V1_SOURCE+"#BroadcastTwoDim",note="original symbolic rational division retained")
    if name in {"Where","Select"}:
        dtype=out
        def cost(size,repeats):
            return (2*linear("v1","Cast",dtype,size,"float32")+linear("v1","Cast","uint8",size,"float16")+
                    linear("v1","CompareScalarEQ","float16",math.floor((size+127)/16384))+
                    linear("v1","Select","float32",repeats*64)+size*linear("v1","Cast","float32",64,dtype))
        value=cost(n/4*64,n/4) if n<16320 else cost(16320,255)+(cost((n-16320)/4*64,(n-16320)/4) if n>16320 else 0)
        return result(value,V1_SOURCE+"#WhereBasePerf",note="original size/4 expression retained; no silent formula correction")
    if name=="RemovePad":
        return result(linear("v1","GatherMask",dt,math.prod(case["output"]["shape"])),V1_SOURCE+"#RemovePadApi")
    if name=="Gather":
        # Current kernel performs Gather only: indices are already byte offsets, converted on host.
        return result(linear("v1","Gather",dt,n),COMMON_SOURCE+"#GatherPerf",
                      kind="att_primitive",note="bench calls Gather only; exclude ASCIR GatherApi Cast/Muls executed on host here")
    if name=="IsInf":raise NotComparable("no_IsInf_evaluator_registered_in_original_v1",V1_SOURCE)
    if name=="Ceil2Int":raise NotComparable("no_Ceil2Int_evaluator_registered_in_original_v1",V1_SOURCE)
    raise NotComparable("no_matching_v1_model_route",V1_SOURCE)


def dtype_key(dtype):
    return {"float16":"kFloat16","float32":"kFloat32","int16":"kInt16","int32":"kInt32",
            "uint8":"kUInt8","bool":"kBool","int64":"kInt64"}[dtype]


def micro(ops, head=20, latency_override=None):
    latency=0;cost=0;missing=[]
    for op,dt,count in ops:
        key=dt if dt.startswith("k") else dtype_key(dt)
        entries=table("v2_micro.json").get(op,[])
        entry=next((e for e in entries if key in e["dtypes"]),None)
        # Upstream AddVfInstructPerf silently contributes zero when dtype is absent. Surface it as a note.
        if entry is None:missing.append(f"{op}:{key}");continue
        latency=max(latency,entry["latency"]);cost+=entry["throughput"]*count
    return head+(latency if latency_override is None else latency_override)+cost, sorted(set(missing))


def predict_v2(case):
    name=case["instruction"];n=case["params"]["count"]
    dt=case["inputs"][0]["dtype"];out=case["output"]["dtype"]
    rpt=math.ceil(n/(256/WIDTH[dt]));ops=[];head=20;override=None
    recipes=table("v2_recipes.json")
    if name in recipes:
        recipe=recipes[name];repeat=rpt if isinstance(recipe["repeat_elements"],str) else math.ceil(n/recipe["repeat_elements"])
        for term in recipe["ops"]:
            if term["only_half"] and dt!="float16":continue
            parts=term["count"].split("*");count=1
            for part in parts:count*=repeat if part.strip()=="repeat_time" else int(part.strip())
            ops.append((term["op"],dt if term["dtype"]=="input" else term["dtype"],count))
    elif name in {"Maximum","Minimum"}:
        ops=[("kMax" if name=="Maximum" else "kMin",dt,rpt)]
    elif name in {"IsInf","Isnan","IsFinite"}:
        packs=rpt*(2 if dt=="float32" else 1)
        ops=[("kLoad",dt,rpt),("kMaskPack","uint8",packs*2),("kStore","float32",rpt)]
        ops += [("kCompareScalarEQ",dt,2*rpt)] if name=="IsInf" else [("kNe","uint8",rpt)]
        if name=="IsFinite":ops.append(("kMaskOr",dt,rpt))
        override={"IsInf":28,"Isnan":26,"IsFinite":16}[name]
    elif name in COMPARISONS:
        head=44 if WIDTH[dt]==2 else 49
        ops=[("kPlaceholder","uint8",1),("kDuplicate","uint8",2),("kUpdateMask","uint8",2),
             ("kLoad",dt,2*rpt),("k"+name,dt,rpt),("kMaskPack","uint8",rpt*(1 if WIDTH[dt]==2 else 2)),
             ("kSelect","uint8",rpt)]
        value,missing=micro(ops,head)
        return result(value+rpt,V2_SOURCE+"#CompareSpecificPerf",note="dtype-mapped Store contributes 1 cycle per repeat; missing="+str(missing))
    elif name in {"Where","Select"}:
        dt=out;rpt=math.ceil(n/(256/WIDTH[dt]));head=45 if WIDTH[dt]==2 else 49
        ops=[("kPlaceholder","uint8",1),("kLoad","uint8",rpt),("kLoad",dt,2*rpt),
             ("kMaskUnPack","uint8",rpt*(1 if WIDTH[dt]==2 else 2)),("kSelect","int32",rpt),("kStore","int32",rpt)]
    elif name=="Cast":
        repeat=math.ceil(n/64)
        # fp16<->fp32: Cast dtype mapping latency=4,tp=1; Store default latency=0,tp=1; Load=0.
        value,missing=micro([("kLoad",dt,repeat)],0)
        return result(20+max(4,value)+2*repeat,V2_SOURCE+"#CastPerf",note="contiguous fp16<->fp32, one call")
    elif name=="BitwiseAnd":
        rt=rpt/2
        ops=[("kUpdateMask",dt,2*rt+1),("kLoad",dt,4*rt+2),("kAnd",dt,2*rt+1),("kStore",dt,2*rt+1)]
    elif name in {"LogicalAnd","LogicalOr","LogicalNot"}:
        # Original node dtype bool has no table entries: retain that baseline and expose missing terms.
        ops=[("kDuplicate",dt,2),("kUpdateMask",dt,rpt),("kLoad",dt,rpt*(1 if name=="LogicalNot" else 2)),
             ("kCompareScalarEQ" if name=="LogicalNot" else "kCompareScalarNE",dt,rpt*(1 if name=="LogicalNot" else 2)),
             ("kMaskPack",dt,rpt*(2 if WIDTH[dt]==2 else 4)),("kSelect",dt,rpt),("kStore",dt,rpt)]
        if name!="LogicalNot":ops.append(("kMaskAnd" if name=="LogicalAnd" else "kMaskOr",dt,rpt))
    elif name in {"Load","Store"}:return dma(case,"v2")
    elif name in {"Max","Min","Sum","Mean","Prod","Any","All","ReduceMax","ReduceMin","ReduceSum","ReduceMean","ReduceProd","ReduceAny","ReduceAll"}:
        return reduce_v2(case)
    elif name in {"Gather","Ub2ub","ZerosLike"}:
        return result(linear("v2",{"ZerosLike":"Duplicate"}.get(name,name),dt,n),COMMON_SOURCE+"#"+name,
                      kind="att_primitive",note="primitive baseline from V2 parameter table")
    elif name=="RemovePad":
        # Original RemovePadPerf uses input_dims[0], not total output elements.
        ops=[("kVsqz",dt,math.ceil(case["inputs"][0]["shape"][0]/(256/WIDTH[dt])))]
    elif name=="Transpose":
        # Native TransposeExtend<1,2>: output=[cols,rows], input strides=[1,cols].
        a,b=case["inputs"][0]["shape"];rt=math.ceil(a/(256/WIDTH[dt]))
        alignment=128//WIDTH[dt];gather=2*(b%alignment or alignment)
        ops=[("kPlaceholder",dt,1),("kMuls",dt,rt),("kAdds",dt,rt),("kPlaceholder",dt,rt),
             ("kLoad",dt,rt),("kGather2",dt,rt*b*gather),("kStore","float32",rt*b)]
        override=69
    elif name=="Nddma":return nddma_v2(case)
    elif name=="Broadcast":return broadcast_v2(case)
    elif name.startswith("ArgMax"):
        raise NotComparable("no_ArgMax_V2_evaluator_registered_in_frozen_ATT", "models/source/v35/att/api_perf_register/ascir_api_perf_v2.cpp")
    elif name=="Ceil2Int":
        raise NotComparable("ATT_models_Ceil2IntExtend_saturating_cast_but_native_calls_basic_Cast",V2_SOURCE+"#AddFloatToInt32CastPerf")
    else:raise NotComparable("no_matching_v2_model_route",V2_SOURCE)
    value,missing=micro(ops,head,override)
    return result(value,V2_SOURCE+"#"+name+"Perf",note="missing micro dtype entries in upstream (zero contribution): "+str(missing) if missing else "")


def reduce_v2(case):
    """AR, compact, non-reuse, no merge: frozen BuildArReduceCost static branches."""
    source="models/source/v35/att/api_perf_register/ascendc_api_perf/reduce_api_perf_v2.cpp"
    name=case["instruction"].removeprefix("Reduce")
    dtype=case["inputs"][0]["dtype"]
    if dtype=="bool":dtype="uint8" # the native template parameter is uint8_t
    if name in {"Sum","Mean","Prod"} and dtype!="float32":
        raise NotComparable("upstream_reduce_requires_fp32_but_native_API_runs_fp16",source+"#ValidateReduceDtype")
    a,r=case["inputs"][0]["shape"]
    if case["params"].get("axis")!=1:raise NotComparable("only_AR_contract_implemented",source)
    vl=256//WIDTH[dtype]
    binary={"Max":"kMax","Min":"kMin","Any":"kMax","All":"kMin","Sum":"kAdd","Mean":"kAdd","Prod":"kMul"}[name]
    reduce_op={"Max":"kReduceMax","Min":"kReduceMin","Any":"kReduceAny","All":"kReduceAll","Sum":"kVcadd","Mean":"kVcadd","Prod":"kMul"}[name]
    logical=name in {"Any","All"}
    unaligned=False if logical or r==1 else (r*WIDTH[dtype])%32!=0
    def individual(op,repeats,count):
        return 0 if count==0 else micro([(op,dtype,repeats*count)])[0]
    def group(repeats,loads,binaries,stores):
        return individual("kLoad",repeats,loads)+individual(binary,repeats,binaries)+individual("kStore",repeats,stores)
    if r<=vl:
        loads=2 if unaligned else 1
        value=individual("kLoad",a,loads)+individual(reduce_op,a,1)+individual("kStore",a,loads)
    else:
        main=1<<(r.bit_length()-1);tail=r-main
        if not unaligned:
            if tail==0:main//=2;tail=main
        base=max(1,main//vl);folds=base.bit_length()-1
        value=0
        if tail:
            repeats=math.ceil(tail/vl)
            body=micro([("kLoad",dtype,a*(4 if unaligned else 2)),(binary,dtype,a),
                        ("kStore",dtype,a*(2 if unaligned else 1))],head=0)[0]
            value+=64+repeats*body
        current=base
        for _ in range(folds//4):
            current/=16
            value+=current*group(a,16,15,1)
        trailing=folds%4
        value+=group(a,1<<trailing,(1<<trailing)-1,1)
    return result(value,source+"#BuildArReduceCost",note="static AR/non-reuse/no-merge branch; original head-cost grouping retained")


def nddma_v2(case):
    source="models/source/v35/att/api_perf_register/nddma_model.cpp"
    p=case["params"];a,b=p["repeats"];dt=case["inputs"][0]["dtype"];size=WIDTH[dt]
    if p["gm_strides"] != [b+16,1] or p["ub_strides"] != [b,1]:
        raise NotComparable("NDDMA_port_only_supports_current_padded_row_case",source)
    data=table("nddma_params.json")
    direct=b==1
    coeff=data["direct"]["kSize"+str(size)] if direct else data["legacy"]["kB"+str(size*8)]
    dims=[(a,b+16,1)] if direct else [(b,1,1),(a,b+16,b)]
    value=a*b*size/coeff["t1"]+coeff["h1"]
    ip=op=0;inner=False
    for i,(dim,gs,us) in enumerate(dims):
        active=min(1,dim-1)
        gs=abs(gs-ip)+1 if inner else gs
        us=abs(us-op)+1 if inner else us
        byte_count=math.prod(d[0] for d in dims[i:])*size
        stride=min(128,gs*size);g=min(1,us-1)
        ng=(coeff["a1"]+coeff["a2"]*byte_count)*stride
        ngu=(coeff["b1"]+coeff["b2"]*stride+(coeff["b3"]+coeff["b4"]*stride)*byte_count)*g
        value+=active*(ng+ngu)
        ip+=active*dim*dims[i][1];op+=active*dim*dims[i][2];inner=inner or active>0
    return result(value,source+"#BuildNddmaCoreCycles",scope="AIV_MTE2",
                  note="single-core; physical direct-1D for unit inner dimension, otherwise normalized ND residual")


def broadcast_v2(case):
    source="models/source/v35/att/api_perf_register/ascendc_api_perf/broadcast_last_axis_perf_v2.cpp"
    dt=case["inputs"][0]["dtype"];src=case["inputs"][0]["shape"];a,b=case["output"]["shape"]
    vl=256//WIDTH[dt];block=32//WIDTH[dt]
    if src==[1,1]:
        ops=[("kLoad",dt,1),("kUpdateMask",dt,math.ceil(a*b/vl)),("kStore",dt,math.ceil(a*b/vl))]
    elif src[1]==1:
        if b>=vl/2 and b!=block:
            repeats=math.ceil(b/vl)
            ops=[("kLoad",dt,a),("kStore",dt,a*repeats)]
            if b>vl and b%block==0:
                ops.append(("kUpdateMask",dt,a*repeats))
            else:
                ops.append(("kPlaceholder",dt,1))
            value,missing=micro(ops)
            return result(value,source+"#AddRegularBranch",note="rank-2 last-axis regular broadcast")
        if b>=vl/2 or b==block:raise NotComparable("Broadcast_port_requires_current_last_axis_width_4",source)
        idx="kInt16" if WIDTH[dt]==2 else "kInt32";reg="kUInt16" if WIDTH[dt]==2 else "kUInt32"
        ops=[("kDuplicate",idx,1),("kPlaceholder",idx,1),("kDiv",idx,1),("kStore",idx,1)]
        two=a*b>=vl;gather=math.ceil(a/(vl/b)) if two else 1
        if two:ops += [("kDuplicate",reg,1),("kMuls",reg,gather-1),("kAdd",reg,gather-1),("kAdds",reg,1)]
        else:ops.append(("kUpdateMask",dt,1))
        ops += [("kLoad",reg,1),("kPlaceholder",reg,gather),("kStore",dt,gather)]
        if two:ops.append(("kPlaceholder",dt,1))
    else:
        source=source.replace('broadcast_last_axis','broadcast_nlast_axis')
        if b<vl/2:raise NotComparable("Broadcast_nlast_gather_case_outside_current_10_case_contract",source)
        if b<=vl:
            ops=[("kUpdateMask",dt,1),("kLoad",dt,1),("kStore",dt,a),("kPlaceholder",dt,1)]
        elif b%block:
            factor=b//vl
            ops=[("kLoad",dt,1+a*factor),("kStore",dt,a*(factor+1)),("kPlaceholder",dt,1)]
        else:
            factor=math.ceil(b/vl)
            ops=[("kUpdateMask",dt,a*factor),("kLoad",dt,a*factor),("kStore",dt,a*factor)]
    value,missing=micro(ops)
    return result(value,source, note="rank-2 const-rank, no scalar-broadcast flag; missing micro entries="+str(missing))


def common(case):
    name=case["instruction"];n=math.prod(case["inputs"][0]["shape"])
    if name=="DropOut":return result(n/f32(50.05)*f32(.99)+f32(74.52),COMMON_SOURCE+"#DropoutCompute")
    if name=="FlashSoftmax":
        last=case["inputs"][0]["shape"][-1]
        return result(n/f32(.89)*(f32(6.14)/(last+f32(-5.60))+f32(.06))+f32(44.39),V1_SOURCE+"#SoftmaxFlashV2")
    if name=="MatMul":
        p=case["params"];m=p["m"]/16;k=p["k"]/16;w=p["n"]/16
        fa=k*f32(1.2069)+f32(0.0000000014)
        fb=w*f32(.9217)+f32(0.0000000026)
        ra=w*f32(.9504)+f32(20.0944);rb=m*f32(.8999)+f32(.3985)
        cycles=(m*k/f32(4.7087)+m*k/f32(62.2890)*ra)*fa+(k*w/f32(4.7087)+k*w/f32(62.2890)*rb)*fb
        ratio=m*k/f32(37316800400.0)+w*k/f32(172892216000.0)+m*w/f32(87941155700.0)
        ratio+=m*f32(.005784)+w*f32(.003456)+k*f32(.009211)
        raise NotComparable("original_MatmulCompute_predicts_AIC_MTE2_not_measured_AIC_MAC",
                            COMMON_SOURCE+"#MatmulCompute",cycles/ratio)
    if name.startswith("Move"):
        p=case["params"];m,k,w=p["m"],p["k"],p["n"]
        rows,cols,sz=(k,w,2) if name=="MoveL1ToL0b" else (m,w,4) if name.startswith("MoveL0c") else (m,k,2)
        bw={"MoveGmToL1":32,"MoveL2ToL1":110,"MoveL1ToL0a":512,"MoveL1ToL0b":256,"MoveL0cToL2":86,"MoveL0cToGm":32}[name]
        start=210 if name=="MoveGmToL1" else 26 if name in {"MoveL1ToL0a","MoveL1ToL0b"} else 0
        raw=(rows*cols*sz/bw+start)*256/(cols-1 if cols!=1 else 1)
        raise NotComparable("original_copy_model_single_call_vs_paired_stage_difference_including_barriers",V1_SOURCE+"#"+name,raw)
    return None

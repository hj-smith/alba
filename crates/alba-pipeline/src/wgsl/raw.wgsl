// 起始两维为 CFA 像素。每次 dispatch 之间由 wgpu 执行存储屏障。
@group(0) @binding(0) var<uniform> p: array<vec4f,9>;
@group(0) @binding(1) var<storage,read> raw: array<u32>;
@group(0) @binding(2) var<storage,read> src: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> dst: array<vec4f>;
@group(0) @binding(4) var<storage,read> maps: array<f32>;

fn wh()->vec2u {return vec2u(p[0].xy);}
fn cells()->vec2u {return (wh()+1u)/2u;}
fn pos(a:vec2u,size:vec2u)->u32 {return a.x+a.y*size.x;}
fn phase(a:vec2u)->u32 {return a.x%2u+2u*(a.y%2u);}
fn color(a:vec2u)->u32 {return u32(p[1][phase(a)]);}
fn signal(a:vec2u)->f32 {
    let i=pos(a,wh());
    let value=(raw[i/2u]>>(16u*(i%2u)))&65535u;
    let k=phase(a);
    return (f32(value)-p[2][k])/(p[3][k]-p[2][k]);
}

struct Guide {rgb:vec3f, valid:vec3f}
fn guide(cell:vec2u)->Guide {
    var rgb=vec3f(0);
    var valid=vec3f(0);
    for(var k=0u;k<4u;k++){
        let a=2u*cell+vec2u(k%2u,k/2u);
        if any(a>=wh()){continue;}
        let v=signal(a);
        if v<1.0 {
            let c=color(a);
            rgb[c]+=v*p[4][c];
            valid[c]+=1.0;
        }
    }
    return Guide(rgb/max(valid,vec3f(1)),min(valid,vec3f(1)));
}

@compute @workgroup_size(16,16)
fn seeds(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=cells()){return;}
    let g=guide(id.xy);
    var r=vec3f(0);
    if all(g.rgb>vec3f(0.0001)){r=g.rgb/dot(g.rgb,vec3f(1));}
    dst[pos(id.xy,cells())]=vec4f(r,0);
}

@compute @workgroup_size(16,16)
fn propagate(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=cells()){return;}
    let i=pos(id.xy,cells());
    let radius=i32(p[0].z);
    if radius>1 && src[i].x>0.0 {dst[i]=src[i];return;}
    var s=src[i].xyz*4.0;
    for(var y=-1;y<=1;y++){
        for(var x=-1;x<=1;x++){
            let a=vec2i(id.xy)+vec2i(x,y)*radius;
            if all(a>=vec2i(0)) && all(a<vec2i(cells())){s+=src[pos(vec2u(a),cells())].xyz;}
        }
    }
    dst[i]=vec4f(s/max(dot(s,vec3f(1)),0.00001),0);
}

fn restored(a:vec2u)->f32 {
    let value=signal(a);
    let c=color(a);
    var v=value*p[4][c];
    if value>=1.0 && p[0].w>0.0 {
        let cell=a/2u;
        let r=src[pos(cell,cells())].xyz;
        let g=guide(cell);
        let d=dot(r,g.valid);
        if d>0.0 {v+=p[0].w*max(0.0,r[c]*(dot(g.rgb,vec3f(1))/d)-v);}
    }
    return v;
}

@compute @workgroup_size(16,16)
fn recover(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=wh()){return;}
    dst[pos(id.xy,wh())]=vec4f(restored(id.xy),0,0,0);
}

fn mirror(q:vec2i)->vec2u {
    let d=vec2i(wh())-1;
    let x=abs(q)%(2*d);
    return vec2u(min(x,2*d-x));
}
fn sample_cfa(q:vec2i)->f32 {return src[pos(mirror(q),wh())].x;}
const X=vec2i(1,0);
const Y=vec2i(0,1);
const axis=array<vec2i,4>(X,-X,Y,-Y);
const diagonal=array<vec2i,4>(X+Y,Y-X,X-Y,-X-Y);

@compute @workgroup_size(16,16)
fn lowpass(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=wh()){return;}
    let a=vec2i(id.xy);
    let v=sample_cfa(a);
    let l=(4.0*v+2.0*(sample_cfa(a+X)+sample_cfa(a-X)+sample_cfa(a+Y)+sample_cfa(a-Y))
        +sample_cfa(a+X+Y)+sample_cfa(a-X+Y)+sample_cfa(a+X-Y)+sample_cfa(a-X-Y))/16.0;
    dst[pos(id.xy,wh())]=vec4f(v,l,0,0);
}

@compute @workgroup_size(16,16)
fn green(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=wh()){return;}
    let i=pos(id.xy,wh());
    let a=vec2i(id.xy);
    let center=src[i];
    var g=center.x;
    if color(id.xy)!=1u {
        var sum=0.0;
        var weights=0.0;
        for(var k=0u;k<4u;k++){
            let dir=axis[k];
            let other=src[pos(mirror(a+dir),wh())];
            let grad=abs(center.x-sample_cfa(a+dir*2))+abs(other.x-sample_cfa(a-dir))+abs(other.x-sample_cfa(a+3*dir));
            let w=1.0/(0.00001+grad*grad);
            let ratio=(center.y-other.y)/(abs(center.y)+abs(other.y)+0.0001);
            sum+=w*other.x*(1.0+ratio);
            weights+=w;
        }
        g=sum/weights;
    }
    dst[i]=vec4f(center.x,g,0,0);
}

@compute @workgroup_size(16,16)
fn demosaic(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=wh()){return;}
    let i=pos(id.xy,wh());
    let a=vec2i(id.xy);
    let c=color(id.xy);
    var rgb=vec3f(src[i].y);
    rgb[c]=src[i].x;
    for(var t=0u;t<=2u;t+=2u){
        if t==c {continue;}
        var sum=0.0;
        var weights=0.0;
        for(var k=0u;k<4u;k++){
            let dir=select(diagonal[k],axis[k],c==1u);
            let j=mirror(a+dir);
            if color(j)!=t {continue;}
            let other=src[pos(j,wh())];
            let grad=abs(rgb.y-other.y)+abs(other.x-sample_cfa(a-dir));
            let w=1.0/(0.00001+grad*grad);
            sum+=w*(other.x-other.y);
            weights+=w;
        }
        rgb[t]+=sum/weights;
    }
    dst[i]=vec4f(rgb,1);
}

@compute @workgroup_size(16,16)
fn preview(@builtin(global_invocation_id) id:vec3u){
    if any(id.xy>=wh()/2u){return;}
    var rgb=vec3f(0);
    for(var k=0u;k<4u;k++){
        let a=id.xy*2u+vec2u(k%2u,k/2u);
        rgb[color(a)]+=restored(a);
    }
    rgb.y*=0.5;
    dst[pos(id.xy,wh()/2u)]=vec4f(rgb,1);
}

// 逆序操作记录，首项为长度。前置增益按源像素逐点计算。
fn warp(k:u32,q:vec2f,extent:vec2f)->vec2f {
    let center=extent*vec2f(maps[k+2],maps[k+3]);
    let m=max(length(max(center,extent-center)),0.0000001192);
    let a=(q-center)/m;
    let r=dot(a,a);
    let f=maps[k+4]+r*(maps[k+5]+r*(maps[k+6]+r*maps[k+7]));
    let t=vec2f(maps[k+8],maps[k+9]);
    return center+m*(a*f+2.0*a.x*a.y*t+(r+2.0*a*a)*t.yx);
}
fn gain(k:u32,q:vec2f,size:vec2f)->f32 {
    let corner=vec2u(vec2f(maps[k+2],maps[k+3]));
    let a=vec2u(max(floor(q+0.5),vec2f(0)));
    if any(a<corner)||any(a>=vec2u(vec2f(maps[k+4],maps[k+5]))){return 1.0;}
    if any((a-corner)%vec2u(vec2f(maps[k+6],maps[k+7]))!=vec2u(0)){return 1.0;}
    let n=vec2u(vec2f(maps[k+8],maps[k+9]));
    let origin=vec2f(maps[k+10],maps[k+11]);
    let spacing=vec2f(maps[k+12],maps[k+13]);
    let xy=clamp(((q+0.5)/size-origin)/spacing,vec2f(0),vec2f(n-1u));
    let t=fract(xy);
    let lo=vec2u(xy);
    let hi=min(lo+1u,n-1u);
    let x=k+14u+lo.x;
    let y=k+14u+hi.x;
    let j=lo.y*n.x;
    let l=hi.y*n.x;
    return mix(mix(maps[x+j],maps[y+j],t.x),mix(maps[x+l],maps[y+l],t.x),t.y);
}
fn at(a:vec2u,size:vec2u,c:u32,start:u32,end:u32)->f32 {
    var v=src[pos(a,size)][c];
    for(var k=start;k<end;k+=u32(maps[k])){v*=gain(k,vec2f(a),vec2f(size));}
    return v;
}

@compute @workgroup_size(16,16)
fn working(@builtin(global_invocation_id) id:vec3u){
    let size=vec2u(p[8].xy);
    if any(id.xy>=size){return;}
    var rgb=vec3f(0);
    for(var c=0u;c<3u;c++){
        var q=vec2f(id.xy);
        var g=1.0;
        let end=u32(maps[c+1]);
        var k=u32(maps[c]);
        while k<end {
            if maps[k+1]==0.0 {break;}
            if maps[k+1]==1.0 {q=warp(k,q,vec2f(size-1u));}
            else {g*=gain(k,q,vec2f(size));}
            k+=u32(maps[k]);
        }
        q=clamp(q,vec2f(0),vec2f(size-1u));
        let lo=vec2u(q);
        let hi=min(lo+1u,size-1u);
        let t=fract(q);
        let r=mix(at(lo,size,c,k,end),at(vec2u(hi.x,lo.y),size,c,k,end),t.x);
        let s=mix(at(vec2u(lo.x,hi.y),size,c,k,end),at(hi,size,c,k,end),t.x);
        rgb[c]=mix(r,s,t.y)*g;
    }
    dst[pos(id.xy,size)]=vec4f(mat3x3f(p[5].xyz,p[6].xyz,p[7].xyz)*rgb,1);
}

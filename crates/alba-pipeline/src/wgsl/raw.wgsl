// 起始两维为 CFA 像素。每次 dispatch 之间由 wgpu 执行存储屏障。
@group(0) @binding(0) var<uniform> p: array<vec4f,22>;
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
    return (f32(value)-p[2][k])/max(p[3][k]-p[2][k],1.0);
}
fn clip_ratio()->f32 {return select(p[8].z,1.0,p[8].z<=0.0);}

struct Guide {rgb:vec3f, valid:vec3f}
fn guide(cell:vec2u)->Guide {
    var rgb=vec3f(0);
    var valid=vec3f(0);
    let clip=clip_ratio();
    for(var k=0u;k<4u;k++){
        let a=2u*cell+vec2u(k%2u,k/2u);
        if any(a>=wh()){continue;}
        let v=signal(a);
        if v<clip {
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
    if value>=clip_ratio() && p[0].w>0.0 {
        let cell=a/2u;
        let r=src[pos(cell,cells())].xyz;
        let g=guide(cell);
        let d=dot(r,g.valid);
        if d>0.0 {
            v+=p[0].w*max(0.0,r[c]*(dot(g.rgb,vec3f(1))/d)-v);
        } else {
            let max_wb=max(p[4].x,max(p[4].y,p[4].z));
            v+=p[0].w*max(0.0,max_wb-v);
        }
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

fn profile_curve(x:f32)->f32 {
    let n=u32(p[8].w);
    if n<2u {return x;}
    let start=u32(maps[3]);
    var lo=0u;
    var hi=n;
    while lo<hi {
        let mid=(lo+hi)/2u;
        if maps[start+2u*mid]<=x {lo=mid+1u;} else {hi=mid;}
    }
    let a=start+2u*(max(lo,1u)-1u);
    if lo==0u || lo==n {return x+(maps[a+1]-maps[a]);}
    return maps[a+1]+(maps[a+3]-maps[a+1])*((x-maps[a])/(maps[a+2]-maps[a]));
}

fn cell(i:u32)->vec3f {return vec3f(maps[i],maps[i+1],maps[i+2]);}
fn hsv_column(j:u32,ns:u32,y:f32)->vec3f {
    return mix(cell(j+3u*u32(y)),cell(j+3u*min(u32(y)+1u,ns-1u)),fract(y));
}
fn hsv_layer(k:u32, dim:vec4f,x:f32,y:f32)->vec3f {
    let nh=u32(dim.x); let ns=u32(dim.y);
    let a=u32(x)%nh; let b=(a+1u)%nh;
    let i=u32(abs(dim.w))+3u*k*nh*ns;
    return mix(hsv_column(i+3u*a*ns,ns,y),hsv_column(i+3u*b*ns,ns,y),fract(x));
}
fn map_hsv(dim:vec4f,c:vec3f)->vec3f {
    let v=max(c.r,max(c.g,c.b));
    let d=v-min(c.r,min(c.g,c.b));
    if dim.x==0.0 || v<=0.0 || d<=1e-7 {return c;}
    var hue=0.0;
    if c.r==v {hue=(c.g-c.b)/d;} else if c.g==v {hue=2.0+(c.b-c.r)/d;} else {hue=4.0+(c.r-c.g)/d;}
    let s=min(d/v,1.0);
    var value=v;
    if dim.w<0.0 {value=select(1.055*pow(v,1.0/2.4)-0.055,v*12.92,v<0.0031308);}
    let x=select(hue,hue+6.0,hue<0.0)*(dim.x/6.0);
    let y=s*(dim.y-1.0);
    let z=clamp(value,0.0,1.0)*(dim.z-1.0);
    let shift=mix(hsv_layer(u32(z),dim,x,y),hsv_layer(min(u32(z)+1u,u32(dim.z)-1u),dim,x,y),fract(z));
    let h=hue+shift.x/60.0;
    var val=value*shift.z;
    if dim.w<0.0 {val=select(pow((val+0.055)/1.055,2.4),val/12.92,val<0.04045);}
    let a=vec3f(h,h+4.0,h+2.0);
    let ramp=abs(a-6.0*floor(a/6.0)-3.0)-1.0;
    return mix(vec3f(1.0),clamp(ramp,vec3f(0),vec3f(1)),clamp(s*shift.y,0.0,1.0))*val;
}
fn tone(c:vec3f)->vec3f {
    if p[8].w<2.0 {return c;}
    let lo=min(c.x,min(c.y,c.z));
    let hi=max(c.x,max(c.y,c.z));
    let a=profile_curve(lo);
    return vec3f(a)+(c-lo)*((profile_curve(hi)-a)/max(hi-lo,1e-8));
}
fn working_light(input:vec3f)->vec3f {
    let v=transpose(mat3x3f(1.0981479,-0.1075178,0.0093699,-0.03646216,1.0458641,-0.009402,-0.0179108,-0.04807714,1.065988))*input;
    let rgb=mat3x3f(p[19].xyz,p[20].xyz,p[21].xyz)*v;
    let peak=max(rgb.x,max(rgb.y,rgb.z));
    var c=v;
    if peak>0.93 {c*=(0.93+0.04*(peak-0.93)/(peak-0.89))/peak;}
    let coded=mat3x3f(p[13].xyz,p[14].xyz,p[15].xyz)*c;
    let delta=pow(saturate(coded),vec3f(1.0/p[12].w))-p[12].z;
    let limit=select(vec3f(p[12].y),vec3f(p[12].x),delta<vec3f(0));
    let d=delta/pow(1.0-pow(abs(delta)/limit,vec3f(1.5)),vec3f(2.0/3.0));
    return mat3x3f(p[16].xyz,p[17].xyz,p[18].xyz)*exp2(d*(16.5/p[12].w)-2.47393);
}
fn calibrate(v:vec3f,xy:vec2f,size:vec2f)->vec3f {
    let delta=xy+0.5-size*0.5;
    let r2=4.0*dot(delta,delta)/dot(size,size);
    let rgb=(v*p[5].w)*(1.0+r2*(p[11].x+p[11].y*r2));
    if p[9].x==0.0 && p[10].x==0.0 && p[8].w==0.0 {return rgb;}
    let c=transpose(mat3x3f(0.8352062,0.04879131,0.11600249,0.05401918,0.92892325,0.01705757,-0.00233835,0.0363207,0.96601766))*rgb;
    let result=transpose(mat3x3f(1.200625,-0.05746481,-0.1431602,-0.06992096,1.0806055,-0.01068459,0.00553516,-0.04076812,1.035233))*tone(map_hsv(p[10],map_hsv(p[9],c)));
    if p[7].w>0.0 {return working_light(result);}
    return result;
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
    var v=mat3x3f(p[5].xyz,p[6].xyz,p[7].xyz)*rgb;
    if p[6].w==0.0 {v=calibrate(v,vec2f(id.xy),vec2f(size));}
    dst[pos(id.xy,size)]=vec4f(v,1);
}
const LUMA=vec3f(0.2627,0.678,0.0593);
@group(0) @binding(5) var<storage,read> grid:array<vec4f>;
fn cell_step()->u32 {return u32(p[11].z);}
@compute @workgroup_size(16,16)
fn chroma_grid(@builtin(global_invocation_id) id:vec3u){
    let size=vec2u(p[8].xy);
    let step=cell_step();
    let origin=id.xy*step;
    if any(origin>=size){return;}
    let end=min(origin+step,size);
    var sum=vec3f(0);
    for(var y=origin.y;y<end.y;y++){
        for(var x=origin.x;x<end.x;x++){
            sum+=src[y*size.x+x].xyz;
        }
    }
    let n=end-origin;
    dst[pos(id.xy,(size+step-1u)/step)]=vec4f(sum/f32(n.x*n.y),1);
}
fn chroma_mean(xy:vec2u,center:vec3f,noise:f32)->vec3f {
    let step=cell_step();
    let size=(vec2u(p[8].xy)+step-1u)/step;
    let uv=(vec2f(xy)+0.5)/f32(step)-0.5;
    let start=max(xy/step,vec2u(3))-3u;
    let end=min(xy/step+4u,size);
    var acc=vec4f(0);
    for(var y=start.y;y<end.y;y++){
        for(var x=start.x;x<end.x;x++){
            let c=grid[y*size.x+x].xyz;
            let diff=c-center;
            let dl=dot(diff,LUMA);
            let d2=dl*dl+0.06*dot(diff,diff);
            let r=uv-vec2f(vec2u(x,y));
            let space=max(1.0-dot(r,r)/12.25,0.0);
            let weight=space*space*(1.0-smoothstep(1.0,3.5,d2/noise));
            acc+=vec4f(c,1)*weight;
        }
    }
    if acc.w>0.0 {return acc.xyz/acc.w;}
    return center;
}

// 16×16 输出共用四像素边界。所有线程都要越过屏障，含末组的越界线程。
var<workgroup> tile:array<vec3f,576>;
@compute @workgroup_size(16,16)
fn capture(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_id) local:vec3u){
    let size=vec2u(p[8].xy);
    for(var j=local.y*16u+local.x;j<576u;j+=256u){
        let xy=vec2i(id.xy-local.xy)+vec2i(i32(j%24u),i32(j/24u))-4;
        tile[j]=src[pos(vec2u(clamp(xy,vec2i(0),vec2i(size)-1)),size)].xyz;
    }
    workgroupBarrier();
    if any(id.xy>=size){return;}
    let i=i32(local.y*24u+local.x)+100;
    let v=tile[i];
    let l=dot(v,LUMA);
    let noise=p[11].w*(max(l,0.0)+0.002);
    var sum=0.0;
    var sq=0.0;
    for(var dy=-4;dy<=4;dy++){
        for(var dx=-4;dx<=4;dx++){
            let d=dot(tile[i+24*dy+dx]-v,LUMA);
            sum+=d;
            sq+=d*d;
        }
    }
    let variance=max(sq-sum*sum/81.0,0.0)/81.0;
    let sigma=sqrt(variance/noise);
    let flat=1.0-smoothstep(1.0,1.35,sigma);
    let range_noise=8.0*noise;
    var y_sum=0.0;
    var weights=0.0;
    var chroma=vec4f(0);
    let radius=select(2,4,flat>0.0);
    let edge_noise=range_noise+0.08*(l*l+0.0001);
    for(var dy=-radius;dy<=radius;dy++){
        for(var dx=-radius;dx<=radius;dx++){
            let diff=tile[i+24*dy+dx]-v;
            let dl=dot(diff,LUMA);
            let d2=dl*dl+0.06*dot(diff,diff);
            let space=1.0-f32(dx*dx+dy*dy)/50.0;
            let weight=space*(1.0-smoothstep(1.0,3.5,d2/range_noise));
            y_sum+=dl*weight;
            weights+=weight;
            let cw=space/(1.0+d2/edge_noise);
            chroma+=vec4f(diff,1)*cw;
        }
    }
    let dl=flat*y_sum/weights;
    var delta=chroma.xyz/chroma.w;
    if flat>0.0 {
        let mean=chroma_mean(id.xy,v+delta,range_noise);
        let scaled=mean*((l+dl+0.005)/(max(dot(mean,LUMA),0.0)+0.005));
        delta=mix(delta,scaled-v,flat);
    }
    var out=v+(delta-dot(delta,LUMA))+dl;
    if p[4].w>0.0 && sigma>1.35 {
        let axial=tile[i-1]+tile[i+1]+tile[i-24]+tile[i+24];
        let corners=tile[i-25]+tile[i-23]+tile[i+23]+tile[i+25];
        let outer=tile[i-2]+tile[i+2]+tile[i-48]+tile[i+48];
        let high=l-dot(4.0*v+2.0*axial+corners,LUMA)*0.0625;
        let medium=l-dot(outer,LUMA)*0.25;
        let limit=0.32*(max(l,0.0)+0.005);
        let detail=clamp(1.35*high+0.88*medium,-limit,limit);
        let gain=p[4].w*smoothstep(1.35,2.4,sigma)*(1.0-smoothstep(0.12,0.38,sqrt(variance)));
        out*=1.0+detail*gain/(max(l,0.0)+0.005);
    }
    dst[pos(id.xy,size)]=vec4f(calibrate(out,vec2f(id.xy),vec2f(size)),1);
}

// ABI 由 Finish::pack 填充。底图、外观表和显示表驻留显存。
@group(0) @binding(0) var<storage,read> scene: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output_rgb: array<u32>;
@group(0) @binding(2) var<uniform> u: array<vec4f,42>;
@group(0) @binding(3) var<storage,read> points: array<vec2f>;
@group(0) @binding(4) var<storage,read> look: array<vec4f>;
@group(0) @binding(5) var<storage,read> display: array<vec4f>;

fn mat(k:u32) -> mat3x3f {
    return mat3x3f(u[k].xyz,u[k+1].xyz,u[k+2].xyz);
}

fn curve(start:u32, count:u32, x:f32) -> f32 {
    let t=saturate(x)*f32(count-1);
    let i=min(u32(t),count-2);
    return mix(points[start+i].y,points[start+i+1].y,t-f32(i))+(x-saturate(x));
}

fn agx(rgb:vec3f) -> vec3f {
    let x=(log2(max(mat(26)*rgb,vec3f(0.000001)))+12.47393)/16.5;
    let d=(saturate(x)-10.0/16.5)*2.4;
    let limit=select(vec3f(u[3].y),vec3f(u[3].x),d<vec3f(0));
    let y=u[3].z+d/pow(1.0+pow(abs(d)/limit,vec3f(1.5)),vec3f(1.0/1.5));
    return mat(29)*pow(max(y,vec3f(0)),vec3f(2.4));
}

fn grade(v:vec3f) -> vec3f {
    let a=mat(32)*v;
    let lms=sign(a)*pow(abs(a),vec3f(1.0/3.0));
    let lab=vec3f(dot(lms,vec3f(0.21045426,0.7936178,-0.004072047)),
        dot(lms,vec3f(1.9779985,-2.4285922,0.4505937)),
        dot(lms,vec3f(0.025904037,0.78277177,-0.80867577)));
    let chroma=length(lab.yz);
    var angle=0.0;
    if chroma>0.0000001 { angle=atan2(lab.z,lab.y); }
    var h=degrees(angle);
    if h<28.0 { h+=360.0; }
    var k=4u;
    while k<11u && h>u[k+1].w { k++; }
    let next=select(k+1,4u,k==11u);
    let end=select(u[next].w,388.0,k==11u);
    let change=mix(u[k].xyz,u[next].xyz,smoothstep(u[k].w,end,h))*smoothstep(0.005,0.05,chroma);
    angle+=change.x;
    let curved=vec3f(lab.x+change.z,vec2f(cos(angle),sin(angle))*chroma*(1.0+change.y));
    let x=curved.x-u[16].x;
    let w=u[16].y;
    let s=1.0-smoothstep(0.3-w,0.3+w,x);
    let hi=smoothstep(0.7-w,0.7+w,x);
    let r=curved+u[12].xyz*s+u[13].xyz*(1.0-s-hi)+u[14].xyz*hi+u[15].xyz;
    let l=vec3f(dot(r,vec3f(1,0.39633778,0.21580376)),
        dot(r,vec3f(1,-0.105561346,-0.06385417)),
        dot(r,vec3f(1,-0.08948418,-1.2914855)));
    return mat(35)*(l*l*l);
}

fn encode(v:vec3f, mode:u32) -> vec3f {
    let x=max(v,vec3f(0));
    if mode==4u {return pow(x,vec3f(1.0/2.4));}
    if mode==1u {return pow(x,vec3f(1.0/2.1992188));}
    if mode==2u {return select(1.099*pow(x,vec3f(0.45))-0.099,v*4.5,v<vec3f(0.018));}
    if mode==3u {return v;}
    return select(1.055*pow(x,vec3f(1.0/2.4))-0.055,12.92*v,v<=vec3f(0.0031308));
}

fn decode(v:vec3f, mode:u32) -> vec3f {
    let x=max(v,vec3f(0));
    if mode==4u {return pow(x,vec3f(2.4));}
    if mode==1u {return pow(x,vec3f(2.1992188));}
    if mode==2u {return select(pow((x+0.099)/1.099,vec3f(1.0/0.45)),v/4.5,v<vec3f(0.081));}
    if mode==3u {return v;}
    return select(pow((x+0.055)/1.055,vec3f(2.4)),v/12.92,v<=vec3f(0.04045));
}

fn node(i:u32, icc:bool) -> vec3f {
    if icc {return display[i].xyz;}
    return look[i].xyz;
}

// 排序三个分数坐标，沿四面体的三条边依次累加差值。
fn tetra(v:vec3f,n:u32,icc:bool) -> vec3f {
    let p=saturate(v)*f32(n-1);
    let a=min(vec3u(p),vec3u(n-2));
    let f=p-vec3f(a);
    let stride=vec3u(1,n,n*n);
    let b=a.x+a.y*n+a.z*n*n;
    var i=0u;
    var j=1u;
    var k=2u;
    if f[i]<f[j] {let t=i;i=j;j=t;}
    if f[j]<f[k] {let t=j;j=k;k=t;}
    if f[i]<f[j] {let t=i;i=j;j=t;}
    let c0=node(b,icc);
    let c1=node(b+stride[i],icc);
    let c2=node(b+stride[i]+stride[j],icc);
    let c3=node(b+1+n+n*n,icc);
    return c0+f[i]*(c1-c0)+f[j]*(c2-c1)+f[k]*(c3-c2);
}

@compute @workgroup_size(256)
fn finish(@builtin(global_invocation_id) gid:vec3u) {
    let index=gid.x+gid.y*65535u*256u;
    if index>=arrayLength(&scene) {return;}
    let luma=vec3f(0.2627002,0.67799807,0.059301715);
    var v=scene[index].xyz*u[0].xyz*u[0].w;
    let y=max(dot(v,luma),0.0);
    let l=y/(y+0.18);
    let ev=u[1].x*(l-0.5)*2.0+u[1].y*l*l+u[1].z*(1.0-l)*(1.0-l)+u[1].w*l*l*l*l;
    v=v*exp2(ev)+u[2].x*0.04*(1.0-l);
    let gray=vec3f(dot(v,luma));
    let sat=max(1.0+u[2].y,0.0)*(1.0+u[2].z*(1.0-saturate(max(v.x,max(v.y,v.z))-min(v.x,min(v.y,v.z)))));
    v=gray+(v-gray)*sat;
    var start=0u;
    for(var k=0u;k<4u;k++){
        let n=u32(u[41][k]);
        if n>0u {
            if k==0u {
                let y0=dot(v,luma);
                v+=vec3f(curve(start,n,y0)-y0);
            } else {v[k-1]=curve(start,n,v[k-1]);}
            start+=n;
        }
    }
    if u[2].w==1.0 {v=agx(v);}
    if u[2].w==2.0 {
        let t=pow(max(v,vec3f(0)),vec3f(1.35));
        v=t/(t+0.82*pow(0.18,0.35));
    }
    if u[2].w==3.0 {let r=max(v,vec3f(0));v=r/(1.0+r);}
    if u[16].z>0.0 {v=grade(v);}
    if u[17].x>0.0 && u[17].y>0.0 {
        let input=saturate(mat(20)*v);
        let mode=u32(u[17].z);
        let coord=(encode(input,mode)-u[18].xyz)/(u[19].xyz-u[18].xyz);
        let mapped=decode(tetra(coord,u32(u[17].x),false),mode);
        v+=mat(23)*(mapped-input)*u[17].y;
    }
    if u[16].w>0.0 {v=tetra(encode(v,0),u32(u[16].w),true);}
    else {v=encode(mat(38)*v,0);}
    if u[2].y<=-1.0 { v=vec3f(dot(saturate(v),vec3f(0.2126,0.7152,0.0722))); }
    let rgb=saturate(v);
    if arrayLength(&output_rgb)==arrayLength(&scene) {
        let c=vec3u(rgb*255.0+0.5);
        output_rgb[index]=c.x|(c.y<<8u)|(c.z<<16u)|0xff000000u;
    } else {
        let c=bitcast<vec4u>(vec4f(rgb,1.0));
        output_rgb[index*4u]=c.x;
        output_rgb[index*4u+1u]=c.y;
        output_rgb[index*4u+2u]=c.z;
        output_rgb[index*4u+3u]=c.w;
    }
}

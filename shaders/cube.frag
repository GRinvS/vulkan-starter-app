#version 450
layout(location=0) in vec3 fragColor;
layout(location=1) in vec3 worldPosition;
layout(location=2) in vec3 worldNormal;
layout(location=0) out vec4 outColor;
layout(set=0,binding=1,std140) uniform Lighting {
    vec4 albedo; vec4 specular; vec4 lightDirection; vec4 lightColor;
    vec4 ambient; vec4 cameraPosition;
} u;
void main() {
    vec3 N = normalize(worldNormal);
    vec3 L = normalize(-u.lightDirection.xyz);
    vec3 V = normalize(u.cameraPosition.xyz-worldPosition);
    vec3 sum = L+V;
    vec3 H = sum / max(length(sum), 0.00001);
    vec3 base = mix(vec3(1.0), fragColor, u.albedo.w)*u.albedo.rgb;
    float diffuse = max(dot(N,L),0.0);
    float highlight = diffuse > 0.0 ? pow(max(dot(N,H),0.0),u.specular.w) : 0.0;
    vec3 color = base*u.ambient.rgb*u.ambient.w +
        (base*diffuse + u.specular.rgb*highlight)*u.lightColor.rgb*u.lightColor.w;
    outColor = vec4(color,1.0);
}

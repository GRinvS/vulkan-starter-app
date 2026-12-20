#version 450
layout(location=0) in vec2 fragUV;
layout(location=1) in vec3 worldPosition;
layout(location=2) in vec3 worldNormal;
layout(location=0) out vec4 outColor;
layout(set=0,binding=0,std140) uniform ModelData {
    mat4 model; mat4 view; mat4 proj; mat4 lightViewProj;
    vec4 specular; vec4 lightDirection; vec4 lightColor; vec4 ambient; vec4 cameraPosition;
} u;
layout(set=0,binding=1) uniform sampler2D albedoTexture;
layout(set=0,binding=2) uniform sampler2DShadow shadowMap;

float visibilityFromSun(vec3 worldPos) {
    vec4 clip = u.lightViewProj * vec4(worldPos, 1.0);
    vec3 ndc = clip.xyz / clip.w;
    // Vulkan zero-to-one depth; only X and Y are converted from [-1,1].
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv,vec2(0.0))) || any(greaterThanEqual(uv,vec2(1.0))) ||
        ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    // Hardware depth comparison returns 1 for a lit point and 0 for a shadowed point.
    return texture(shadowMap, vec3(uv, ndc.z));
}
void main() {
    vec3 N = normalize(worldNormal);
    vec3 L = normalize(-u.lightDirection.xyz);
    vec3 V = normalize(u.cameraPosition.xyz-worldPosition);
    vec3 sum = L+V;
    vec3 H = sum / max(length(sum), 0.00001);
    vec3 base = texture(albedoTexture,fragUV).rgb;
    float diffuse = max(dot(N,L),0.0);
    float highlight = diffuse > 0.0 ? pow(max(dot(N,H),0.0),u.specular.w) : 0.0;
    float visibility = visibilityFromSun(worldPosition);
    vec3 color = base*u.ambient.rgb*u.ambient.w +
        visibility*(base*diffuse + u.specular.rgb*highlight)*u.lightColor.rgb*u.lightColor.w;
    outColor = vec4(color,1.0);
}

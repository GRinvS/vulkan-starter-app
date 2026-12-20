#version 450
layout(location=0) in vec3 inPosition;
layout(location=1) in vec2 inUV;
layout(location=2) in vec3 inNormal;
layout(location=0) out vec2 fragUV;
layout(location=1) out vec3 worldPosition;
layout(location=2) out vec3 worldNormal;
layout(set=0,binding=0,std140) uniform ModelData {
    mat4 model; mat4 view; mat4 proj; mat4 lightViewProj;
    vec4 specular; vec4 lightDirection; vec4 lightColor; vec4 ambient; vec4 cameraPosition;
} u;
void main() {
    vec4 world = u.model * vec4(inPosition,1.0);
    gl_Position = u.proj * u.view * world;
    worldPosition = world.xyz;
    worldNormal = transpose(inverse(mat3(u.model))) * inNormal;
    fragUV = inUV;
}

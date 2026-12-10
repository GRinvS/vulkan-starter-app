#version 450
layout(location=0) in vec3 inPosition;
layout(location=1) in vec3 inColor;
layout(location=2) in vec3 inNormal;
layout(location=0) out vec3 fragColor;
layout(location=1) out vec3 worldPosition;
layout(location=2) out vec3 worldNormal;
layout(set=0,binding=0) uniform UniformBufferObject { mat4 model; mat4 view; mat4 proj; } ubo;
void main() {
    vec4 world = ubo.model * vec4(inPosition,1.0);
    gl_Position = ubo.proj * ubo.view * world;
    worldPosition = world.xyz;
    worldNormal = transpose(inverse(mat3(ubo.model))) * inNormal;
    fragColor = inColor;
}

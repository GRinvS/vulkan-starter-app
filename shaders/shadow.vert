#version 450
layout(location=0) in vec3 inPosition;
layout(set=0,binding=0,std140) uniform ModelData {
    mat4 model; mat4 view; mat4 proj; mat4 lightViewProj;
    vec4 specular; vec4 lightDirection; vec4 lightColor; vec4 ambient; vec4 cameraPosition;
} u;
void main() {
    gl_Position = u.lightViewProj * u.model * vec4(inPosition,1.0);
}

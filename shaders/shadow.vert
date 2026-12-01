#version 450
layout(location = 0) in vec3 inPosition;

layout(set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 padding;
} model_data;

layout(push_constant) uniform PushConsts {
    mat4 light_view_projection;
    int model_index;
    float time;
} push;

void main() {
    gl_Position = push.light_view_projection * model_data.model * vec4(inPosition, 1.0);
}

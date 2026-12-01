#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec4 camera_position;
    vec4 directional_light_direction;
    vec4 directional_light_color;
    vec4 ambient_light;
    ivec4 light_counts;
} scene;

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

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out vec4 fragLightSpacePos;

void main() {
    vec4 worldPos = model_data.model * vec4(inPosition, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = mat3(model_data.model) * inNormal;
    fragTexCoord = inTexCoord;
    fragLightSpacePos = push.light_view_projection * worldPos;
    gl_Position = scene.view_projection * worldPos;
}

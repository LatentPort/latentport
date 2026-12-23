#pragma once
#include <string>
#include <vector>

struct common_params;
struct llama_context;

namespace lptune {
void arguments(int & argc, char ** argv);
bool enabled();
void configure(common_params & params, bool instance);
void prepare(const std::string & model);
void check(llama_context * ctx);
void apply(llama_context * ctx, int sequence);
void upload(const std::vector<float> & packed);
void edit(float ** states, float strength = 1.0f);
}

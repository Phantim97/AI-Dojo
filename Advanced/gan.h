#pragma once

#include <torch/torch.h>

class GAN
{
public:
	torch::nn::Sequential Generator{ nullptr };
	torch::nn::Sequential Discriminator{ nullptr };

	GAN(int64_t image_size, int64_t hidden_size, int64_t latent_size)
	{
		Generator = torch::nn::Sequential
		{
			torch::nn::Linear(latent_size, hidden_size),
			torch::nn::ReLU(),
			torch::nn::Linear(hidden_size, hidden_size),
			torch::nn::ReLU(),
			torch::nn::Linear(hidden_size, image_size),
			torch::nn::Tanh()
		};

		Discriminator = torch::nn::Sequential
		{
			torch::nn::Linear(image_size, hidden_size),
			torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2)),
			torch::nn::Linear(hidden_size, hidden_size),
			torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2)),
			torch::nn::Linear(hidden_size, 1),
			torch::nn::Sigmoid()
		};
	}
};

//Discriminator loss: how wrong it is on real images (target 1) plus how wrong on fakes (target 0).
//binary_cross_entropy, because there is one output: cross_entropy softmaxes over the classes, and
//with one class the softmax is always 1, so that loss is always 0 and real images teach nothing.
//Both mistakes add up: subtracting the fake loss would reward being fooled.
inline torch::Tensor discriminator_loss(const torch::Tensor& real_outputs, const torch::Tensor& fake_outputs)
{
	const torch::Tensor d_loss_real = torch::nn::functional::binary_cross_entropy(real_outputs, torch::ones_like(real_outputs));
	const torch::Tensor d_loss_fake = torch::nn::functional::binary_cross_entropy(fake_outputs, torch::zeros_like(fake_outputs));
	return d_loss_real + d_loss_fake;
}

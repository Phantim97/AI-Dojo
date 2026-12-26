#include <cmath>

#include "gan.h"
#include "test.h"

constexpr int64_t image_size = 28 * 28;
constexpr int64_t hidden_size = 256;
constexpr int64_t latent_size = 64;

TEST(discriminator_is_six_layers_ending_in_sigmoid)
{
	// Before the fix the last Linear sat inside LeakyReLU's brackets, so the model didn't build.
	GAN gan(image_size, hidden_size, latent_size);
	CHECK(gan.Discriminator->size() == 6);

	const torch::Tensor out = gan.Discriminator->forward(torch::randn({8, image_size}));
	CHECK(out.sizes() == torch::IntArrayRef({8, 1}));
	CHECK(out.min().item<double>() > 0.0);
	CHECK(out.max().item<double>() < 1.0);
}

TEST(generator_makes_images_in_tanh_range)
{
	GAN gan(image_size, hidden_size, latent_size);
	const torch::Tensor fake = gan.Generator->forward(torch::randn({8, latent_size}));
	CHECK(fake.sizes() == torch::IntArrayRef({8, image_size}));
	CHECK(fake.abs().max().item<double>() <= 1.0);
}

TEST(cross_entropy_on_one_output_is_always_zero)
{
	// Why the old real-image loss taught nothing: a softmax over one class is always 1.
	const torch::Tensor outputs = torch::rand({16, 1});
	const torch::Tensor loss = torch::nn::functional::cross_entropy(outputs, torch::ones({16, 1}));
	CHECK(near(loss.item<double>(), 0.0, 1e-7));
}

TEST(real_loss_is_not_zero_on_first_batch)
{
	torch::manual_seed(1);
	GAN gan(image_size, hidden_size, latent_size);
	const torch::Tensor real = gan.Discriminator->forward(torch::rand({100, image_size}) * 2 - 1);
	const torch::Tensor real_only = torch::nn::functional::binary_cross_entropy(real, torch::ones_like(real));
	CHECK(real_only.item<double>() > 0.1);
}

TEST(loss_is_the_sum_of_both_mistakes)
{
	const torch::Tensor r = torch::full({4, 1}, 0.5);
	const torch::Tensor f = torch::full({4, 1}, 0.5);
	// Guessing 0.5 on everything costs ln 2 on each side.
	CHECK(near(discriminator_loss(r, f).item<double>(), 2 * std::log(2.0), 1e-6));

	// A near-perfect discriminator has a loss near zero; a fooled one has a large loss.
	const torch::Tensor good = discriminator_loss(torch::full({4, 1}, 0.999), torch::full({4, 1}, 0.001));
	const torch::Tensor fooled = discriminator_loss(torch::full({4, 1}, 0.001), torch::full({4, 1}, 0.999));
	CHECK(good.item<double>() < 0.01);
	CHECK(fooled.item<double>() > 10.0);
}

TEST(training_separates_real_from_fake)
{
	// A few discriminator steps should push D(real) up and D(fake) down.
	// With the old real - fake loss, D(fake) went up: it learned to be fooled.
	torch::manual_seed(2);
	GAN gan(image_size, hidden_size, latent_size);
	torch::optim::Adam opt(gan.Discriminator->parameters(), torch::optim::AdamOptions(0.0002));

	const torch::Tensor real_images = torch::rand({64, image_size}) * 2 - 1;
	const torch::Tensor fake_images = gan.Generator->forward(torch::randn({64, latent_size})).detach();

	const double real_before = gan.Discriminator->forward(real_images).mean().item<double>();
	const double fake_before = gan.Discriminator->forward(fake_images).mean().item<double>();

	for (int step = 0; step < 50; ++step)
	{
		const torch::Tensor loss = discriminator_loss(gan.Discriminator->forward(real_images),
		                                              gan.Discriminator->forward(fake_images));
		opt.zero_grad();
		loss.backward();
		opt.step();
	}

	const double real_after = gan.Discriminator->forward(real_images).mean().item<double>();
	const double fake_after = gan.Discriminator->forward(fake_images).mean().item<double>();
	CHECK(real_after > real_before + 0.1);
	CHECK(fake_after < fake_before - 0.1);
}

int main()
{
	return run_all();
}

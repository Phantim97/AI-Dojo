#include "cnn.h"
#include "test.h"

TEST(layers_fit_together)
{
	// layer3 used to expect 16 channels while layer2 gives 32
	ConvNet net(10);
	const torch::Tensor out = net.forward(torch::randn({2, 3, 32, 32}));
	CHECK(out.sizes() == torch::IntArrayRef({2, 10}));
}

TEST(it_can_learn_two_images)
{
	torch::manual_seed(1);
	ConvNet net(2);
	const torch::Tensor images = torch::randn({2, 3, 32, 32});
	const torch::Tensor labels = torch::tensor({0, 1}, torch::kInt64);
	torch::optim::Adam optimizer(net.parameters(), torch::optim::AdamOptions(0.01));
	for (int step = 0; step < 30; ++step)
	{
		optimizer.zero_grad();
		torch::nn::functional::cross_entropy(net.forward(images), labels).backward();
		optimizer.step();
	}
	CHECK(net.forward(images).argmax(1).equal(labels));
}

int main()
{
	return run_all();
}

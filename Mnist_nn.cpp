#include<bits/stdc++.h>
#include <fstream>
#include <vector>
#include <cstdint>
#include <stdexcept>

std::mt19937 rng(std::random_device{}());

uint32_t readBigEndianInt(std::ifstream& file) {
    unsigned char bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);
    return (uint32_t(bytes[0]) << 24) | (uint32_t(bytes[1]) << 16) |
           (uint32_t(bytes[2]) << 8)  |  uint32_t(bytes[3]);
}

struct MnistData {
    std::vector<std::vector<double>> images; // each image flattened to 784 doubles, scaled [0,1]
    std::vector<int> labels;                  // 0-9
};

MnistData loadMnist(const std::string& imagePath, const std::string& labelPath) {
    std::ifstream imgFile(imagePath, std::ios::binary);
    std::ifstream lblFile(labelPath, std::ios::binary);
    if (!imgFile.is_open() || !lblFile.is_open())
        throw std::runtime_error("Could not open MNIST files");

    uint32_t imgMagic = readBigEndianInt(imgFile);
    uint32_t numImages = readBigEndianInt(imgFile);
    uint32_t rows = readBigEndianInt(imgFile);
    uint32_t cols = readBigEndianInt(imgFile);

    uint32_t lblMagic = readBigEndianInt(lblFile);
    uint32_t numLabels = readBigEndianInt(lblFile);

    if (numImages != numLabels)
        throw std::runtime_error("Image/label count mismatch");

    MnistData data;
    data.images.resize(numImages, std::vector<double>(rows * cols));
    data.labels.resize(numImages);

    for (uint32_t i = 0; i < numImages; ++i) {
        for (uint32_t p = 0; p < rows * cols; ++p) {
            unsigned char pixel;
            imgFile.read(reinterpret_cast<char*>(&pixel), 1);
            data.images[i][p] = pixel / 255.0; // scale to [0,1] — same normalization lesson as before
        }
        unsigned char label;
        lblFile.read(reinterpret_cast<char*>(&label), 1);
        data.labels[i] = label;
    }

    return data;
}
double relu(double z) {
    return std::max(0.0, z);
}
std::vector<double> softmax(const std::vector<double>& z) {
    // subtract max for numerical stability (prevents e^large_number from overflowing)
    double maxZ = *std::max_element(z.begin(), z.end());

    std::vector<double> exp_z(z.size());
    double sumExp = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        exp_z[i] = std::exp(z[i] - maxZ);
        sumExp += exp_z[i];
    }

    std::vector<double> result(z.size());
    for (size_t i = 0; i < z.size(); ++i) {
        result[i] = exp_z[i] / sumExp;
    }
    return result;
}
double crossEntropyLoss(const std::vector<double>& predicted, int trueLabel) {
    double p = predicted[trueLabel];
    p = std::max(p, 1e-12); // avoid log(0)
    return -std::log(p);
}
std::vector<double> softmaxCrossEntropyGrad(const std::vector<double>& predicted, int trueLabel) {
    std::vector<double> grad = predicted; // copy p_i
    grad[trueLabel] -= 1.0;               // subtract y_i (which is 1 only at trueLabel)
    return grad;
}
struct Layer {
    int inputSize, outputSize;
    std::vector<std::vector<double>> W; // W[out][in]
    std::vector<double> b;               // b[out]
};

Layer makeLayer(int inputSize, int outputSize) {
    Layer layer;
    layer.inputSize = inputSize;
    layer.outputSize = outputSize;
    layer.W.assign(outputSize, std::vector<double>(inputSize));
    layer.b.assign(outputSize, 0.0);

    // He initialization: good default for ReLU layers
    std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / inputSize));
    for (auto& row : layer.W)
        for (auto& w : row)
            w = dist(rng);

    return layer;
}
struct LayerOutput {
    std::vector<double> z; // pre-activation
    std::vector<double> a; // post-activation
};

LayerOutput forwardLayer(const Layer& layer, const std::vector<double>& input, bool useRelu) {
    LayerOutput out;
    out.z.resize(layer.outputSize);
    out.a.resize(layer.outputSize);

    for (int o = 0; o < layer.outputSize; ++o) {
        double sum = layer.b[o];
        for (int i = 0; i < layer.inputSize; ++i) {
            sum += layer.W[o][i] * input[i];
        }
        out.z[o] = sum;
        out.a[o] = useRelu ? relu(sum) : sum; // linear if useRelu==false
    }

    return out;
}
struct LayerGrad {
    std::vector<std::vector<double>> dW; // same shape as W
    std::vector<double> db;              // same shape as b
    std::vector<double> dInput;          // same shape as input
};

// dOut: gradient of loss w.r.t. this layer's OUTPUT (after activation) — passed in from downstream
LayerGrad backwardLayer(const Layer& layer, const std::vector<double>& input,
                         const LayerOutput& out, const std::vector<double>& dOut,
                         bool useRelu) {
    LayerGrad grad;
    grad.dW.assign(layer.outputSize, std::vector<double>(layer.inputSize, 0.0));
    grad.db.assign(layer.outputSize, 0.0);
    grad.dInput.assign(layer.inputSize, 0.0);

    for (int o = 0; o < layer.outputSize; ++o) {
        // Step A: chain through the activation function
        double dz;
        if (useRelu) {
            dz = dOut[o] * (out.z[o] > 0 ? 1.0 : 0.0); // ReLU derivative
        } else {
            dz = dOut[o]; // linear activation, derivative is 1
        }

        // Step B: gradient w.r.t. bias (dz/db = 1, always)
        grad.db[o] = dz;

        // Step C: gradient w.r.t. weights, and accumulate gradient w.r.t. input
        for (int i = 0; i < layer.inputSize; ++i) {
            grad.dW[o][i] = dz * input[i];         // dz/dW[o][i] = input[i]
            grad.dInput[i] += dz * layer.W[o][i];  // SUM over all o's — this is the branching!
        }
    }

    return grad;
}
struct Network {
    Layer hidden; // 31 -> 16
    Layer output; // 16 -> 3
};
Network makeNetwork() {
    Network net;
    net.hidden = makeLayer(784, 128);
    net.output = makeLayer(128, 10);
    return net;
}
struct ForwardResult {
    LayerOutput hiddenOut;
    LayerOutput outputOut;    // outputOut.z = logits, we won't use outputOut.a here
    std::vector<double> probs; // softmax(outputOut.z) — this is our actual prediction
};

ForwardResult forward(const Network& net, const std::vector<double>& input) {
    ForwardResult result;
    result.hiddenOut = forwardLayer(net.hidden, input, /*useRelu=*/true);
    result.outputOut = forwardLayer(net.output, result.hiddenOut.a, /*useRelu=*/false); // linear, gives raw logits in .z (and .a, same thing since useRelu=false)
    result.probs = softmax(result.outputOut.a); // apply softmax on top
    return result;
}
struct NetworkGrad {
    LayerGrad hiddenGrad;
    LayerGrad outputGrad;
};
NetworkGrad backward(const Network& net, const std::vector<double>& input,
                      const ForwardResult& fwd, int trueLabel) {
    NetworkGrad grads;

    // dL/dz for output layer = p - y  (the clean result we just derived)
    std::vector<double> dOutput = softmaxCrossEntropyGrad(fwd.probs, trueLabel);

    // backward through output layer.
    // IMPORTANT: useRelu=false here means backwardLayer treats this as "linear activation",
    // i.e. it multiplies dOutput by derivative=1 -- which is exactly what we want,
    // since dOutput is ALREADY dL/dz (we bypassed a separate activation derivative
    // by deriving softmax+cross-entropy together)
    grads.outputGrad = backwardLayer(net.output, fwd.hiddenOut.a, fwd.outputOut,
                                      dOutput, /*useRelu=*/false);

    std::vector<double> dHidden = grads.outputGrad.dInput;

    grads.hiddenGrad = backwardLayer(net.hidden, input, fwd.hiddenOut,
                                      dHidden, /*useRelu=*/true);

    return grads;
}


int predictedClass(const std::vector<double>& probs) {
    return std::distance(probs.begin(), std::max_element(probs.begin(), probs.end()));
}
void applyGrad(Layer& layer, const LayerGrad& grad, double lr) {
    for (int o = 0; o < layer.outputSize; ++o) {
        layer.b[o] -= lr * grad.db[o];
        for (int i = 0; i < layer.inputSize; ++i) {
            layer.W[o][i] -= lr * grad.dW[o][i];
        }
    }
}

void trainStep(Network& net, const std::vector<double>& input, int trueLabel, double lr) {
    ForwardResult fwd = forward(net, input);
    NetworkGrad grads = backward(net, input, fwd, trueLabel);

    applyGrad(net.hidden, grads.hiddenGrad, lr);
    applyGrad(net.output, grads.outputGrad, lr);
}

double evaluateTestAccuracy(Network& net, const MnistData& testData) {
    int correct = 0;
    for (size_t i = 0; i < testData.images.size(); ++i) {
        ForwardResult fwd = forward(net, testData.images[i]);
        if (predictedClass(fwd.probs) == testData.labels[i]) correct++;
    }
    return double(correct) / testData.images.size();
}

int main() {
    MnistData trainData = loadMnist(
        "D:\\Executive Assistant\\train-images.idx3-ubyte",
        "D:\\Executive Assistant\\train-labels.idx1-ubyte"
    );

    Network net = makeNetwork();
    double lr = 0.01;
    int epochs = 3; // full passes over all 60000 images

    for (int epoch = 0; epoch < epochs; ++epoch) {
        int correct = 0;
        double totalLoss = 0.0;

        for (size_t i = 0; i < trainData.images.size(); ++i) {
            trainStep(net, trainData.images[i], trainData.labels[i], lr);

            ForwardResult fwd = forward(net, trainData.images[i]);
            totalLoss += crossEntropyLoss(fwd.probs, trainData.labels[i]);
            if (predictedClass(fwd.probs) == trainData.labels[i]) correct++;

            if (i % 5000 == 0) {
                std::cout << "epoch " << epoch << " example " << i
                          << " avg loss so far: " << (totalLoss / (i+1))
                          << " acc so far: " << (double(correct) / (i+1)) << "\n";
            }
        }
    }
    // after training finishes:
	MnistData testData = loadMnist(
	    "D:\\Executive Assistant\\t10k-images.idx3-ubyte",
	    "D:\\Executive Assistant\\t10k-labels.idx1-ubyte"
	);
	double testAcc = evaluateTestAccuracy(net, testData);
	std::cout << "Test accuracy: " << testAcc << "\n";
}

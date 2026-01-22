from cnn_mnist import get_data, Net, train_eval, DEVICE

print(f"\n{'C':<3}|{'D':<3}|{'Acc %':<7}|{'Mac F1':<7}|{'Wtd F1':<7}|{'Time'}")
print("-" * 48)

tr_load = get_data('mnist_train.csv', shuffle=True)
te_load = get_data('mnist_test.csv', shuffle=False)

for c in [2, 3, 4]:
    for d in [1, 2, 3]:
        acc, mac, wtd, t = train_eval(Net(c, d).to(DEVICE), tr_load, te_load, epochs=3, verbose=False)
        print(f"{c:<3}|{d:<3}|{acc:05.2f}  |{mac:05.2f}  |{wtd:05.2f}  |{t:.1f}s")
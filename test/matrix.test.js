const chai = require("chai");
const sinon = require("sinon");
const sinonChai = require("sinon-chai");
const fs = require("fs");

const Matrix = require("../matrix");
const gauss = require("../gauss_functions");

chai.use(sinonChai);
const expect = chai.expect;

describe("Matrix Test Doubles", function () {
  afterEach(function () {
    sinon.restore();
  });

  it("should initialize matrix using get_matrix", function () {
    const data = [
      [0, 0, 0],
      [0, 0, 0],
    ];
    const mock = sinon.mock(Matrix.prototype);

    mock.expects("get_matrix").once().withExactArgs(2).returns(data);

    const matrix = new Matrix(2);

    expect(matrix.matrix).to.deep.equal(data);
    mock.verify();
  });

  it("should eliminate a row during forward elimination", function () {
    const matrix = new Matrix(2);
    const mock = sinon.mock(matrix);

    mock.expects("get_rows").once().returns(2);
    mock.expects("get_cols").once().returns(3);

    mock.expects("get").twice().withExactArgs(0, 0).returns(2);

    mock.expects("get").once().withExactArgs(1, 0).returns(4);

    mock.expects("mull_add").once().withExactArgs(1, 0, -2);

    gauss.gauss_forward(matrix);

    mock.verify();
  });

  it("should swap rows when pivot is zero", function () {
    const matrix = new Matrix(2);
    matrix.set(1, 0, 2);

    const mock = sinon.mock(matrix);

    mock.expects("swap_with_nonzero_row").once().withExactArgs(0);

    mock.expects("mull_add").never();

    gauss.gauss_forward(matrix);

    mock.verify();
  });

  it("should calculate solutions during backward elimination", function () {
    const matrix = new Matrix(2);
    const mock = sinon.mock(matrix);

    mock.expects("get_rows").once().returns(2);
    mock.expects("get_cols").once().returns(3);

    mock.expects("get").once().withExactArgs(1, 2).returns(3);
    mock.expects("get").once().withExactArgs(1, 1).returns(1);
    mock.expects("get").once().withExactArgs(0, 1).returns(1);
    mock.expects("get").once().withExactArgs(0, 2).returns(7);
    mock.expects("get").once().withExactArgs(0, 0).returns(2);

    const result = gauss.gauss_backward(matrix);

    expect(result).to.deep.equal([2, 3]);
    mock.verify();
  });

  it("should return null for an inconsistent matrix", function () {
    const matrix = new Matrix(1);
    const mock = sinon.mock(matrix);

    mock.expects("exists_wrong_row").once().returns(true);
    mock.expects("exists_zero_row").never();

    const result = gauss.gauss(matrix);

    expect(result).to.be.null;
    mock.verify();
  });

  it("should return null when a zero row exists", function () {
    const matrix = new Matrix(1);
    const mock = sinon.mock(matrix);

    mock.expects("exists_wrong_row").once().returns(false);
    mock.expects("exists_zero_row").once().returns(true);

    const result = gauss.gauss(matrix);

    expect(result).to.be.null;
    mock.verify();
  });

  it("should solve a valid equation", function () {
    const matrix = new Matrix(1);

    matrix.set(0, 0, 2);
    matrix.set(0, 1, 8);

    const mock = sinon.mock(matrix);

    mock.expects("exists_wrong_row").once().returns(false);
    mock.expects("exists_zero_row").once().returns(false);

    const result = gauss.gauss(matrix);

    expect(result).to.deep.equal([4]);
    mock.verify();
  });

  it("should fill matrix using set when reading input", function () {
    const reader = sinon.stub(fs, "readFileSync");

    reader.withArgs("input.txt", "utf8").returns("1\n2 8\n");

    const mock = sinon.mock(Matrix.prototype);

    mock.expects("set").once().withExactArgs(0, 0, 2);
    mock.expects("set").once().withExactArgs(0, 1, 8);

    const matrix = gauss.read_input();

    expect(matrix.get_rows()).to.equal(1);
    expect(reader).to.have.been.calledOnce;
    expect(reader).to.have.been.calledWith("input.txt", "utf8");

    mock.verify();
  });

  it("should print matrix elements", function () {
    const matrix = new Matrix(1);

    matrix.set(0, 0, 2);
    matrix.set(0, 1, 8);

    const write = sinon.stub(process.stdout, "write").returns(true);
    const log = sinon.stub(console, "log");

    try {
      matrix.printm();
    } finally {
      write.restore();
      log.restore();
    }

    expect(write).to.have.been.calledTwice;
    expect(write).to.have.been.calledWithExactly("2 ");
    expect(write).to.have.been.calledWithExactly("8 ");
    expect(log).to.have.been.calledOnce;
  });
});

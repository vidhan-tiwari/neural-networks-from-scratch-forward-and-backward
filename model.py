"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):

    grads = np.zeros(x.shape , dtype = float)
    x_copy = np.array(x, dtype = float, copy = True)
    # np.nd_index help iterate through every single element of numpy array 
    # as we need differentiation w.r.t.every element in weight or bias array 

    # we change one element at a time and calculate the value of f() for intire input.
    # that helps to measure change w.r.t. single element

    '''
    for ith element 
    d(f)/d(x) = (f(x+eps) -f(x-eps))/2*eps
    at a time only one element of X is perturbated
    '''
    for idx in np.ndindex(x.shape):
        # save the original value 
        orig = x_copy[idx]
        # perturbate this element by adding eps
        x_copy[idx] = orig + eps
        # calculate f(x+eps)
        f_plus = f(x_copy)
        # restore the perturbation 
        x_copy[idx] = orig
        # now do same to calculate f_minus

        x_copy[idx] = orig - eps
        f_minus = f(x_copy)
        x_copy[idx] = orig

        grads[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grads

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    '''
    mathematics to be implemented 
    rel_error = |a-n|\max(|a|,|n|,tol)
    '''
    a = analytic_grad
    n = numeric_grad
    # np.maximum = calculates maximum value of two numpy arrays and returns a new one with maximum element values 
    # np.max() is a reduction operation that converts nparray to single value 
    rel_error = np.abs(a-n)/np.maximum(np.maximum(np.abs(a), np.abs(n)), tol)
    return float(np.max(rel_error))

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W, b = weight_init_fn(in_dim,out_dim)
    
    # incase the return type of parameters is not numpy array
    params = {
      'W' : np.asarray(W, dtype = float),
      'b' : np.asarray(b , dtype = float)
    }

    def forward(x):
      x = np.asarray(x, dtype = float)
      y = x @ params['W'] + params['b']
      cache = x
      return (y,cache)

    def backward(dout,cache):
      dout = np.asarray(dout, dtype = float)
      x = cache

      # analytical gradients derived by gradient chain rule 

      dx = dout @ params['W'].T # this dx is used to back propagate gradient i.e works as 'dout' parameter for the previous layer.
      dW = x.T @ dout
      db = np.sum(dout,axis = 0 )
      grads = {
        'W' : dW,
        'b' : db
      }
      return dx , grads

    return {
      'params' : params,
       'forward' : forward,
       'backward' : backward
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here

    if kind not in ('relu', 'tanh'):
        raise NotImplementedError(f"Unsupported activation kind or not implemented yet: {kind}")

    def forward(x):
      # making cache as a copy of original array 
      cache = np.array(x, dtype = float, copy = True)
      if kind == 'relu':
        y = np.where(x > 0 , x , 0)
      elif kind == 'tanh':
        y = np.tanh(x, dtype = float)
      
      return (y, cache) 

    def backward(dout , cache):
      if kind == 'relu':
        dx = np.where(cache > 0 , 1.0 , 0.0) 
      elif kind == 'tanh':
        dx = 1.0 - np.tanh(cache) ** 2
      # now apply the chain rule
      dx = dx * dout
      return (dx , {})

    return {
      'forward' : forward,
      'backward' : backward,
      'params' : {} # as activation layer has no learnable parameters.
    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    scheme = scheme.lower() 

    if scheme == 'he' or scheme == 'xavier': # implement he-normal
      mean = 0.0

      if scheme == 'he':
        std = np.sqrt(2.0/in_dim)
      else:
        std = np.sqrt(2.0/(in_dim + out_dim))

      W = np.random.normal(loc = mean , scale = std , size = (in_dim , out_dim))

    elif scheme == 'he_uniform' or scheme == 'xavier_uniform': # implement he-uniform
      
      if scheme == 'he_uniform':
        limit = np.sqrt(6.0/in_dim)

      if scheme == 'xavier_uniform':
        limit = np.sqrt(6.0/(in_dim + out_dim))

      W = np.random.uniform(-limit , limit , size = (in_dim , out_dim))
    else :
      raise NotImplementedError(f'unfamiliar weight initialisation technique {scheme}')

    b = np.zeros(out_dim , dtype = float)
    return W,b

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    kind = kind.lower()

    if kind != 'cross_entropy':
      raise NotImplementedError(f"loss type {kind} is not supported")

    else:
      def loss_fn(logits , labels):
        logits = np.asarray(logits, dtype = np.float64)
        labels = np.asarray(labels, dtype = np.int64)
        
        batch_size, num_classes = logits.shape

        # implement numerically stable LogSumExp trick
        # log(sum(exp(x_i))) = max_x + log(sum(exp(x_i - max_x)))

        max_logits = np.max(logits, axis = -1, keepdims = True)
        shifted_logits = logits - max_logits
        sum_exp = np.sum(np.exp(shifted_logits), axis = -1, keepdims = True)
        log_sum_exp = np.squeeze(max_logits, axis = -1) + np.log(np.squeeze(sum_exp, axis = -1))

        correct_class_logits = logits[np.arange(batch_size), labels]

        sample_losses = log_sum_exp - correct_class_logits
        loss = float(np.mean(sample_losses))

        probs = np.exp(shifted_logits) / sum_exp

        d_logits = probs.copy()
        d_logits[np.arange(batch_size), labels] -= 1.0
        d_logits /= batch_size
        return loss, d_logits
      return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    layers = list(layers)

    def forward(x):
        caches = []
        current = x
        for layer in layers:
            current, cache = layer['forward'](current)
            caches.append(cache)
        return current, caches

    def backward(dout, caches):
        grads_list = [None] * len(layers)
        current_dout = dout

        # Iterate in reverse order from layer n-1 down to 0 
        for i in reversed(range(len(layers))):
            current_dout, layer_grads = layers[i]['backward'](current_dout, caches[i])
            grads_list[i] = layer_grads
      
        return current_dout, grads_list

    # De-indented to sit at the make_sequential function scope
    params = [layer.get('params', {}) for layer in layers]

    return {
        'forward': forward,
        'backward': backward,
        'params': params,
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits ,caches = model['forward'](x)
    loss , d_logits = loss_fn(logits, y)
    dx , param_grads = model['backward'](d_logits, caches)
    return loss , param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    if kind != 'sgd':
      raise NotImplementedError(f'The optimizer {kind} has not been implemented')
    
    # this is validation helper function that enforces validation check

    def type_validation(params , grads):
      if type(params) != type(grads):
        raise TypeError(f'Container types of params - {type(params)} and grads- {type(grads)} do not match ')
      else:
        return

    # this is helper recursive function that implements step() recursively
    def _update_inplace(params , grads):
      # since params and grads  have symmetrical containers


      # in case it a numpy array 
      if isinstance(params , np.ndarray):
        type_validation(params , grads)
        params -= grads * lr

      # in case they are lists
      elif isinstance(params , list):
        type_validation(params , grads)
        for param_item , grad_item  in zip(params , grads):
          _update_inplace(param_item , grad_item)
      
      # in case they are dictionary ( or nested dictionaries)
      elif isinstance(params , dict):
        type_validation(params , grads)
        for key in params:
          _update_inplace(params[key], grads[key])

      # when we have assymetrical or unfamiliar container type:
      else:
        raise TypeError(f'Unsupported parameter container type: {type(params)}')
    # Since we have different kinds of parameter containes we need to deel with each one:
    def step(grads):
      _update_inplace(params , grads) # underscore is convetion for in-place operations


    return {'step':step} # a callable(function) was asked to return.

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    loss , param_grads = forward_backward(model , loss_fn , x_batch, y_batch)
    # perform one step in-place update of parameters
    optimizer['step'](param_grads)
    return loss

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    n_samples = x.shape[0] 
    loss_history = []

    for _ in range(epochs):
      perm = rng.permutation(n_samples)
      epoch_loss = 0.0
      num_batches = 0

      for start in range(0, n_samples, batch_size):

        batch_idx = perm[start : start + batch_size]
        epoch_loss += train_step( model, loss_fn, optimizer, x[batch_idx], y[batch_idx] )
        num_batches += 1

      loss_history.append(
          float(epoch_loss / num_batches) if num_batches else 0.0
      )
    return loss_history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    # TODO: your approach here
    rng = np.random.RandomState(seed)

    n_train_per_class = 200
    n_eval_per_class = 50
    x_train , y_train , x_eval , y_eval = [],[],[],[]

    for c in range(num_classes):
      n_total = n_train_per_class + n_eval_per_class
      # sampling random - normal directions of total count train+ eval
      dirs = rng.normal(size = (n_total, input_dim))
      # normalize each row 
      norms = np.linalg.norm(dirs , axis = 1 , keepdims =  True)
      unit_dirs = dirs /np.maximum(norms , 1e-12) # scape mechanism when norm is zero
      radii = (0.5 + 1.0 * c ) + rng.normal(0.0 , 0.08 ,size = (n_total , 1))

      # we get the shell when we multiply radii with unit normal directions
      x_class = unit_dirs * radii

      y_class = np.full(n_total , c , dtype = np.int64)

      x_train.append(x_class[:n_train_per_class])
      x_eval.append(x_class[n_train_per_class:])
      y_train.append(y_class[:n_train_per_class])
      y_eval.append(y_class[n_train_per_class:])
    
    x_train = np.vstack(x_train).astype(np.float64)
    x_eval = np.vstack(x_eval).astype(np.float64)
    y_train = np.concatenate(y_train)
    y_eval = np.concatenate(y_eval)

    rearranged_train_indices = rng.permutation(x_train.shape[0])
    rearranged_eval_indices = rng.permutation(x_eval.shape[0])

    x_train = x_train[rearranged_train_indices]
    y_train = y_train[rearranged_train_indices]

    x_eval = x_eval[rearranged_eval_indices]
    y_eval = y_eval[rearranged_eval_indices]

    # step 2 keeping seed same as global
    np.random.seed(seed)
    layers = []
    hidden_1 = 64
    hidden_2 = 32

    d1 = make_dense(input_dim , hidden_1,initialize_weights) # returns a dict {'params','forward','backward'}
    layers.append(d1)

    a1 = make_activation(kind = 'relu') # also returns same type of dict but 'params' key has an empty dict
    layers.append(a1)

    d2 = make_dense(hidden_1 , hidden_2 , initialize_weights) 
    layers.append(d2)

    a2 = make_activation(kind = 'relu')
    layers.append(a2)

    d3 = make_dense(hidden_2 , num_classes , initialize_weights)
    layers.append(d3)

    model = make_sequential(layers) # model initialisation 
    params = model['params']

    # initialise hyper-parameters
    learning_rate = 0.08
    epochs = 100
    batch_size = 32

    optimizer = make_optimizer(params, lr = learning_rate ) # its a dict with step function as value 
    loss_fn = make_loss() # returns a callable

    #  training returns a list of floats 
    loss_history = train(model , loss_fn, optimizer , x_train , y_train ,epochs, batch_size, seed = seed)

    logits , caches = model['forward'](x_eval)

    # convert logits into solid class labels 
    preds =  np.argmax(logits , axis  = 1 )

    eval_accuracy = float(np.mean(preds == y_eval))

    return model, {
      'accuracy' : eval_accuracy,
      'x': x_eval,
      'y' : y_eval
    }

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

